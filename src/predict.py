import argparse
import os
import numpy as np
from model_io import load_model


def load_csv(path: str):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data[None, :]
    X = data[:, :-1]
    y = data[:, -1].astype(int)
    return X, y


def load_csv_features_only(path: str):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] == 3:
        return data[:, :-1]
    return data


def main():
    ap = argparse.ArgumentParser(description="Run predictions with a saved Perceptron model.")
    ap.add_argument("--model", required=True, help="Path to saved model .npz")
    ap.add_argument("--data", required=True, help="Path to CSV with header x1,x2[,label]")
    ap.add_argument("--out", default="", help="Optional output CSV path to save predictions (adds column 'pred')")
    args = ap.parse_args()

    clf = load_model(args.model)

    # Determine if labels are present
    try:
        X, y = load_csv(args.data)
        has_labels = True
    except Exception:
        X = load_csv_features_only(args.data)
        y = None
        has_labels = False

    preds = clf.predict(X)

    if has_labels:
        acc = float(np.mean(preds == y)) if y.size > 0 else 0.0
        print(f"Accuracy: {acc:.3f}")
    else:
        print("Predictions computed (no labels to score against).")

    if args.out:
        # Load original rows as text to preserve formatting; then append pred column
        raw = np.loadtxt(args.data, delimiter=",", dtype=str, skiprows=1)
        if raw.ndim == 1:
            raw = raw[None, :]
        header = "x1,x2,label,pred" if has_labels else "x1,x2,pred"
        if has_labels:
            out_arr = np.column_stack([raw, preds.astype(str)])
        else:
            out_arr = np.column_stack([raw, preds.astype(str)])
        np.savetxt(args.out, out_arr, delimiter=",", fmt="%s", header=header, comments="")
        print(f"Wrote predictions to: {args.out}")


if __name__ == "__main__":
    main()
