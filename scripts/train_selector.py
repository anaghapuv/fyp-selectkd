"""
train_selector.py -- Train the learned token importance MLP.

Label definition (B3):
    positive = (student_entropy > quantile) AND (teacher_max_prob > threshold)
    negative = everything else

Feature indices (16 total):
    0: student_entropy
    1: teacher_entropy
    2: teacher_max_prob
    3: argmax_agree
    4: in_top5
    5: in_top50
    6: teacher_top1_student_rank
    7: per_token_kl
    8-15: reasoning (rel_pos, dist_newline, follows_eq, in_num_expr,
          is_digit, is_operator, after_hash, step_idx)
"""
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.selector import TokenImportanceMLP


def load_features(feature_dir, max_shards=None):
    shards = sorted(glob.glob(f"{feature_dir}/shard_*.npz"))
    if max_shards:
        shards = shards[:max_shards]
    print(f"Loading {len(shards)} shards from {feature_dir}")

    all_features = []
    for s in shards:
        data = np.load(s)
        feats = data["features"]
        all_features.append(feats.astype("float32"))

    X = np.concatenate(all_features, axis=0)
    print(f"Loaded X={X.shape}")
    return X


def build_label(X, entropy_quantile=0.5, teacher_conf_threshold=0.7):
    student_entropy = X[:, 0]
    teacher_max_prob = X[:, 2]

    median_ent = float(np.quantile(student_entropy, entropy_quantile))
    print(f"Student entropy q={entropy_quantile}: {median_ent:.4f}")
    print(f"Student entropy range: [{student_entropy.min():.4f}, {student_entropy.max():.4f}]")

    uncertain = student_entropy > median_ent
    confident = teacher_max_prob > teacher_conf_threshold
    y = (uncertain & confident).astype("float32")

    print(f"Uncertain: {uncertain.mean():.4f}")
    print(f"Confident: {confident.mean():.4f}")
    print(f"New label positive rate: {y.mean():.4f}")
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", default="data/features_v2")
    parser.add_argument("--out", default="checkpoints/selector_mlp/mlp_v3.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--entropy-quantile", type=float, default=0.5)
    parser.add_argument("--teacher-conf-threshold", type=float, default=0.7)
    args = parser.parse_args()

    X = load_features(args.feature_dir)
    n_features = X.shape[1]
    print(f"n_features = {n_features}")

    y = build_label(X,
                    entropy_quantile=args.entropy_quantile,
                    teacher_conf_threshold=args.teacher_conf_threshold)

    n = len(X)
    perm = np.random.permutation(n)
    n_val = n // 10
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    print(f"Train pos rate: {y_train.mean():.4f}, Val pos rate: {y_val.mean():.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TokenImportanceMLP(n_features=n_features, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCELoss()

    X_train_t = torch.from_numpy(X_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    bs = args.batch_size
    best_bal_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        perm_t = torch.randperm(len(X_train_t))
        total_loss = 0.0
        for i in range(0, len(X_train_t), bs):
            idx = perm_t[i:i + bs]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / len(X_train_t)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = loss_fn(val_pred, y_val_t).item()
            pos_pred = (val_pred > 0.5).float()
            tp = ((pos_pred == 1) & (y_val_t == 1)).sum().item()
            tn = ((pos_pred == 0) & (y_val_t == 0)).sum().item()
            fp = ((pos_pred == 1) & (y_val_t == 0)).sum().item()
            fn = ((pos_pred == 0) & (y_val_t == 1)).sum().item()
            tpr = tp / max(tp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            bal_acc = 0.5 * (tpr + tnr)
            raw_acc = (pos_pred == y_val_t).float().mean().item()
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={raw_acc:.4f} bal_acc={bal_acc:.4f} TPR={tpr:.4f} TNR={tnr:.4f}")
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved MLP to {out_path}")
    print(f"Best balanced accuracy: {best_bal_acc:.4f}")


if __name__ == "__main__":
    main()
