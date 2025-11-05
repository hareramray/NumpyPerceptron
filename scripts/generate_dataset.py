#!/usr/bin/env python3
import argparse
import os
import numpy as np


def make_dataset(n_samples: int, seed: int = 42, centers=(( -2.0, -2.0), (2.0, 2.0)), std: float = 0.8):
    rng = np.random.RandomState(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0
    c0, c1 = np.array(centers[0]), np.array(centers[1])
    X0 = rng.normal(loc=c0, scale=std, size=(n0, 2))
    X1 = rng.normal(loc=c1, scale=std, size=(n1, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def save_csv(path: str, X: np.ndarray, y: np.ndarray):
    data = np.hstack([X, y[:, None]])
    header = "x1,x2,label"
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.6f,%.6f,%d")


def main():
    ap = argparse.ArgumentParser(description="Generate a simple linearly separable binary dataset to CSV.")
    ap.add_argument("--out", default="data", help="Output directory (will be created if missing)")
    ap.add_argument("--train", type=int, default=200, help="Number of training samples")
    ap.add_argument("--test", type=int, default=100, help="Number of test samples")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--std", type=float, default=0.8, help="Cluster standard deviation")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    Xtr, ytr = make_dataset(args.train, seed=args.seed, std=args.std)
    Xte, yte = make_dataset(args.test, seed=args.seed + 1, std=args.std)
    save_csv(os.path.join(args.out, "train.csv"), Xtr, ytr)
    save_csv(os.path.join(args.out, "test.csv"), Xte, yte)
    print(f"Wrote {args.out}/train.csv and {args.out}/test.csv")


if __name__ == "__main__":
    main()
