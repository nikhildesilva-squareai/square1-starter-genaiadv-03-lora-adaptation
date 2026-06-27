"""
End-to-end run:  python -m lora.cli

Fits the frozen base W0 on pretrain, trains a LoRA adapter on finetune_train,
evaluates base vs adapted accuracy on the held-out finetune_test, and writes
outputs/metrics.csv with base_acc, adapted_acc, param_count.

The base-fitting and IO are provided. You implement the LoRA functions in
lora/lora.py; this file calls them.
"""
from __future__ import annotations
import argparse
import csv
import os
import numpy as np

from .lora import lora_param_count, lora_forward, train_lora

R = 2
ALPHA = 2.0


def load_xy(path: str):
    """Load a dataset CSV -> (X float array, y int array). Last column is the label."""
    X, y = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            X.append([float(v) for v in row[:-1]])
            y.append(int(row[-1]))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def fit_base(X, y, d_out: int, lam: float = 1e-3):
    """Fit the frozen base weight W0 (d_in, d_out) by ridge least-squares on one-hot labels."""
    n, d_in = X.shape
    Y = np.zeros((n, d_out))
    Y[np.arange(n), y] = 1.0
    W0 = np.linalg.solve(X.T @ X + lam * np.eye(d_in), X.T @ Y)
    return W0


def accuracy(scores, y) -> float:
    return float((scores.argmax(axis=1) == y).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a from-scratch LoRA adapter and report base vs adapted accuracy.")
    ap.add_argument("--data", default="data", help="Directory holding the three CSVs")
    ap.add_argument("--rank", type=int, default=R)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()

    Xpre, ypre = load_xy(os.path.join(args.data, "pretrain.csv"))
    Xtr, ytr = load_xy(os.path.join(args.data, "finetune_train.csv"))
    Xte, yte = load_xy(os.path.join(args.data, "finetune_test.csv"))
    d_out = int(max(ypre.max(), ytr.max(), yte.max())) + 1
    d_in = Xpre.shape[1]

    # 1. Frozen base
    W0 = fit_base(Xpre, ypre, d_out)
    base_acc = accuracy(Xte @ W0, yte)

    # 2. Train LoRA adapter (you implement train_lora)
    A, B = train_lora(Xtr, ytr, W0, r=args.rank, alpha=args.alpha, d_out=d_out)

    # 3. Adapted evaluation (you implement lora_forward)
    adapted_acc = accuracy(lora_forward(Xte, W0, A, B, args.alpha, args.rank), yte)
    param_count = lora_param_count(d_in, d_out, args.rank)

    print(f"base_acc    = {base_acc:.4f}")
    print(f"adapted_acc = {adapted_acc:.4f}")
    print(f"param_count = {param_count}  (r*(d_in+d_out) = {args.rank}*({d_in}+{d_out}))")

    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["base_acc", "adapted_acc", "param_count"])
        w.writerow([f"{base_acc:.4f}", f"{adapted_acc:.4f}", param_count])
    print("Wrote outputs/metrics.csv")


if __name__ == "__main__":
    main()
