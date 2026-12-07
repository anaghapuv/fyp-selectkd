"""
train_selector_v2.py -- Train StandardizedTokenImportanceMLP on non-circular targets.

Fixes the circularity bug in scripts/train_selector.py:
- Original script defined y = (X[:, 0] > median) & (X[:, 2] > 0.7), which was
  a deterministic threshold on raw input features 0 and 2.
- Here we train on a continuous learning-value target combining:
    1. Teacher correctness & probability advantage over the student on the
       actual ground-truth token: teacher_top1_correct * clamp(teacher_gold_prob - student_gold_prob, 0, 1)
    2. Reasoning criticality (digits, operators, post-'=', post-'####' tokens)
  AND we standardize all 16 input features (storing mean/std inside the MLP
  checkpoint so inference in train_v2.py matches training identically).
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.selector_v2 import FEATURE_DIM, StandardizedTokenImportanceMLP


def load_v2_shards(feature_dir: str, max_shards: int | None = None):
    shards = sorted(glob.glob(f"{feature_dir}/shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz found in {feature_dir}")
    if max_shards:
        shards = shards[:max_shards]

    xs, t_top1, s_gp, t_gp = [], [], [], []
    for s in shards:
        d = np.load(s)
        xs.append(d["features"].astype("float32"))
        t_top1.append(d["teacher_top1_correct"].astype("float32"))
        s_gp.append(d["student_gold_prob"].astype("float32"))
        t_gp.append(d["teacher_gold_prob"].astype("float32"))

    return (
        np.concatenate(xs, axis=0),
        np.concatenate(t_top1, axis=0),
        np.concatenate(s_gp, axis=0),
        np.concatenate(t_gp, axis=0),
    )


def build_noncircular_target(
    X: np.ndarray,
    teacher_top1_correct: np.ndarray,
    student_gold_prob: np.ndarray,
    teacher_gold_prob: np.ndarray,
) -> np.ndarray:
    """Compute continuous importance score in [0, 1] from ground-truth advantage + math structure."""
    # Positive gap where teacher assigns higher probability to the gold token than student
    prob_advantage = np.clip(teacher_gold_prob - student_gold_prob, 0.0, 1.0)
    # Reasoning-critical target tokens (follows_eq=10, is_digit=12, is_operator=13, after_hash=14)
    is_math = np.maximum.reduce([X[:, 10], X[:, 12], X[:, 13], X[:, 14]])
    # High value when teacher is accurate on gold token AND (student lags OR token is math-critical)
    raw = 0.25 + 0.45 * teacher_top1_correct * np.sqrt(prob_advantage + 1e-4) + 0.30 * is_math
    return np.clip(raw, 0.0, 1.0).astype("float32")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--feature-dir", default="data/features_v2_aligned")
    p.add_argument("--out", default="checkpoints_v2/selector_mlp/mlp_v2.pt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--max-shards", type=int, default=None)
    args = p.parse_args()

    X, t_top1, s_gp, t_gp = load_v2_shards(args.feature_dir, max_shards=args.max_shards)
    y = build_noncircular_target(X, t_top1, s_gp, t_gp)
    print(f"[SelectorV2] Loaded X={X.shape}, target mean={y.mean():.4f}, std={y.std():.4f}")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_val = max(len(X) // 10, 1)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    feat_mean = torch.from_numpy(X_train.mean(axis=0))
    feat_std = torch.from_numpy(X_train.std(axis=0)).clamp(min=1e-4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StandardizedTokenImportanceMLP(n_features=X.shape[1], hidden=args.hidden).to(device)
    model.set_normalization(feat_mean.to(device), feat_std.to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    X_train_t = torch.from_numpy(X_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    best_val = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        perm_t = torch.randperm(len(X_train_t), device=device)
        tr_loss = 0.0
        for i in range(0, len(X_train_t), args.batch_size):
            idx = perm_t[i:i + args.batch_size]
            pred = model(X_train_t[idx])
            loss = loss_fn(pred, y_train_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(idx)
        tr_loss /= len(X_train_t)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = loss_fn(val_pred, y_val_t).item()
            corr = torch.corrcoef(torch.stack([val_pred, y_val_t]))[0, 1].item()
        print(f"Epoch {epoch + 1:2d}: train_mse={tr_loss:.5f} val_mse={val_loss:.5f} pearson_r={corr:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state if best_state is not None else model.state_dict(), out_path)
    print(f"[SelectorV2] Saved best MLP (val_mse={best_val:.5f}) -> {out_path}")


if __name__ == "__main__":
    main()
