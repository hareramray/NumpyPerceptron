import argparse
import os
import numpy as np
from perceptron import Perceptron
from model_io import save_model
from plotting import plot_data_and_boundary


def load_csv(path: str):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data[None, :]
    X = data[:, :-1]
    y = data[:, -1].astype(int)
    return X, y


def main():
    ap = argparse.ArgumentParser(description="Train a NumPy Perceptron on a CSV dataset.")
    ap.add_argument("--train", default=os.path.join("data", "train.csv"), help="Path to training CSV")
    ap.add_argument("--test", default=os.path.join("data", "test.csv"), help="Path to test CSV (optional)")
    ap.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    ap.add_argument("--epochs", type=int, default=25, help="Number of epochs")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--no-shuffle", action="store_true", help="Disable shuffling within each epoch")
    ap.add_argument("--out-model", default="", help="Optional path to save trained model (e.g., models/perceptron.npz)")
    ap.add_argument("--plot-dir", default="", help="If provided, save a decision-boundary PNG per epoch to this directory (2D features only)")
    ap.add_argument("--plot-every", type=int, default=1, help="Save a plot every N epochs (requires --plot-dir)")
    args = ap.parse_args()

    print(f"Loading train from: {args.train}")
    X_train, y_train = load_csv(args.train)

    X_test, y_test = None, None
    if args.test and os.path.exists(args.test):
        print(f"Loading test from: {args.test}")
        X_test, y_test = load_csv(args.test)

    clf = Perceptron(lr=args.lr, n_epochs=args.epochs, shuffle=not args.no_shuffle, random_state=args.seed)

    # Optional per-epoch plotting via callback
    callback = None
    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)
        def _callback(epoch_idx: int, model: object):
            if epoch_idx % max(1, args.plot_every) != 0:
                return
            try:
                w = getattr(model, 'w_', None)
                if X_train.shape[1] != 2:
                    return
                out_path = os.path.join(args.plot_dir, f"epoch_{epoch_idx:03d}.png")
                plot_data_and_boundary(X_train, y_train, w, out_path, title=f"Epoch {epoch_idx}")
            except Exception:
                # ignore plotting failures during training
                pass
        callback = _callback

    clf.fit(X_train, y_train, epoch_callback=callback)

    train_acc = clf.score(X_train, y_train)
    print(f"Training accuracy: {train_acc:.3f}")
    if X_test is not None:
        test_acc = clf.score(X_test, y_test)
        print(f"Test accuracy:     {test_acc:.3f}")

    print("Mistakes per epoch:", clf.errors_)
    print("Weights:", clf.w_[:-1])
    print("Bias:", clf.w_[-1])

    if args.out_model:
        save_model(args.out_model, clf)
        print(f"Saved model to: {args.out_model}")

    # Final plot after training (if requested)
    if args.plot_dir and X_train.shape[1] == 2:
        final_path = os.path.join(args.plot_dir, "final.png")
        plot_data_and_boundary(X_train, y_train, clf.w_, final_path, title="Final decision boundary")


if __name__ == "__main__":
    main()
