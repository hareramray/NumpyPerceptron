#!/usr/bin/env python3
import argparse
import os
import numpy as np

def make_exam_dataset(n_samples: int, seed: int = 42, noise: float = 0.02):
    """
    Generate a human-meaningful exam dataset:
      - x1: hours studied per week in the last month (0..20)
      - x2: attendance percentage (50..100)
      - label: pass (1) or fail (0)

    Rule (linear): pass if 0.35*hours + 0.008*attendance - 4 > 0, then optionally flip
    some labels with probability `noise` to simulate imperfections.
    """
    rng = np.random.RandomState(seed)
    hours = rng.uniform(0.0, 20.0, size=n_samples)
    attendance = rng.uniform(50.0, 100.0, size=n_samples)

    # Round features first so labels are consistent with saved values
    hours_r = np.round(hours, 2)
    attendance_r = np.round(attendance, 1)

    score = 0.35 * hours_r + 0.008 * attendance_r - 4.0
    # Label boundary points (score==0) as pass=1 to align with model's >=0 prediction rule
    y = (score >= 0.0).astype(int)

    if noise > 0.0:
        flips = rng.rand(n_samples) < float(noise)
        y[flips] ^= 1

    X = np.column_stack([hours_r, attendance_r])
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def save_csv(path: str, X: np.ndarray, y: np.ndarray):
    header = "x1,x2,label"
    data = np.column_stack([X, y])
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt=["%.2f","%.1f","%d"])


def main():
    ap = argparse.ArgumentParser(description="Generate an exam pass/fail dataset (x1=hours study, x2=attendance, label=0/1).")
    ap.add_argument("--out", default="data", help="Output directory")
    ap.add_argument("--train", type=int, default=300, help="Number of training samples")
    ap.add_argument("--test", type=int, default=150, help="Number of test samples")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--noise", type=float, default=0.02, help="Label noise fraction [0..0.5]")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    Xtr, ytr = make_exam_dataset(args.train, seed=args.seed, noise=args.noise)
    Xte, yte = make_exam_dataset(args.test, seed=args.seed + 1, noise=args.noise)

    train_path = os.path.join(args.out, "exam_train.csv")
    test_path = os.path.join(args.out, "exam_test.csv")

    save_csv(train_path, Xtr, ytr)
    save_csv(test_path, Xte, yte)

    # Write a small readme about the columns
    with open(os.path.join(args.out, "exam_columns.txt"), "w", encoding="utf-8") as f:
        f.write("x1 = hours_studied_per_week (0..20)\n")
        f.write("x2 = attendance_percent (50..100)\n")
        f.write("label = pass(1) / fail(0)\n")

    print(f"Wrote {train_path} and {test_path}")

if __name__ == "__main__":
    main()
