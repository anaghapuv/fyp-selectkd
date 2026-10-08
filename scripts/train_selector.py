"""
train_selector.py -- Train the learned token importance MLP on logged features.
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
        feats = data["features"]   # [N, F] already filtered to completion tokens
        all_features.append(feats.astype("float32"))

    X = np.concatenate(all_features, axis=0)
    # Label = feature index 4 (in_top5), which is the acceptance under fixed rules
    y = X[:, 4].copy()
    print(f"Loaded X={X.shape}, y={y.shape}, positive rate={y.mean():.4f}")
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", default="data/features")
    parser.add_argument("--out", default="checkpoints/selector_mlp/mlp.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    args = parser.parse_args()

    X, y = load_features(args.feature_dir)
    n_features = X.shape[1]
    print(f"n_features = {n_features}")

    n = len(X)
    perm = np.random.permutation(n)
    n_val = n // 10
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TokenImportanceMLP(n_features=n_features, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCELoss()

    X_train_t = torch.from_numpy(X_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    bs = args.batch_size
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(X_train_t))
        total_loss = 0.0
        for i in range(0, len(X_train_t), bs):
            idx = perm[i:i + bs]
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
            val_acc = ((val_pred > 0.5).float() == y_val_t).float().mean().item()
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved MLP to {out_path}")


if __name__ == "__main__":
    main()
