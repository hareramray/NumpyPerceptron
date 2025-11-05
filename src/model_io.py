import os
import numpy as np
from typing import Optional
from perceptron import Perceptron


def save_model(path: str, clf: Perceptron):
    """Save perceptron weights and metadata to a .npz file."""
    if clf.w_ is None:
        raise ValueError("Perceptron has not been trained; no weights to save.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(
        path,
        w=clf.w_,
        lr=np.array([clf.lr], dtype=float),
        n_epochs=np.array([clf.n_epochs], dtype=int),
        shuffle=np.array([int(clf.shuffle)], dtype=int),
        random_state=np.array([clf.random_state if clf.random_state is not None else -1], dtype=int),
    )


def load_model(path: str) -> Perceptron:
    """Load perceptron from a .npz file and return a ready-to-use classifier."""
    with np.load(path) as z:
        lr = float(z["lr"][0])
        n_epochs = int(z["n_epochs"][0])
        shuffle = bool(int(z["shuffle"][0]))
        rs = int(z["random_state"][0])
        random_state: Optional[int] = None if rs == -1 else rs
        w = z["w"].astype(float)
    clf = Perceptron(lr=lr, n_epochs=n_epochs, shuffle=shuffle, random_state=random_state)
    clf.w_ = w.copy()
    return clf
