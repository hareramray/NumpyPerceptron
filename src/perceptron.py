import numpy as np
from typing import Optional, Callable


class Perceptron:
    """Simple Perceptron classifier implemented in NumPy.

    - Labels expected as integers 0/1 externally; internally converted to -1/+1.
    - Stores weights including bias (bias is the last element of w_).
    """

    def __init__(self, lr: float = 0.1, n_epochs: int = 25, shuffle: bool = True, random_state: Optional[int] = None):
        self.lr = lr
        self.n_epochs = n_epochs
        self.shuffle = shuffle
        self.random_state = random_state
        self.w_: Optional[np.ndarray] = None  # weights including bias as last element
        self.errors_: list[int] = []

    def fit(self, X: np.ndarray, y: np.ndarray, epoch_callback: Optional[Callable[[int, object], None]] = None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        y_bin = np.where(y > 0, 1, -1)

        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)
        self.w_ = np.zeros(n_features + 1, dtype=float)  # last element is bias

        self.errors_.clear()
        for epoch_idx in range(self.n_epochs):
            indices = np.arange(n_samples)
            if self.shuffle:
                rng.shuffle(indices)
            errors = 0
            for i in indices:
                xi = X[i]
                yi = y_bin[i]
                activation = float(np.dot(self.w_[:-1], xi) + self.w_[-1])
                y_pred = 1 if activation >= 0.0 else -1
                if y_pred != yi:
                    update = self.lr * yi
                    self.w_[:-1] += update * xi
                    self.w_[-1] += update
                    errors += 1
            self.errors_.append(errors)
            if epoch_callback is not None:
                try:
                    epoch_callback(epoch_idx, self)
                except Exception:
                    # Keep training even if the callback fails
                    pass
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X @ self.w_[:-1] + self.w_[-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return (scores >= 0.0).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        y = np.asarray(y, dtype=int)
        if y.size == 0:
            return 0.0
        return float(np.mean(preds == y))
