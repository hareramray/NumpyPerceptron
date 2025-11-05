from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


def _compute_boundary_points(w: np.ndarray, x_min: float, x_max: float):
    """Given weights w=[w0, w1, b], return two points (x, y) to draw the line.
    Line is w0*x + w1*y + b = 0 -> y = -(w0/w1) x - b/w1. If w1 ~ 0, draw a vertical line x = -b/w0.
    """
    w0, w1, b = w[0], w[1], w[-1]
    eps = 1e-12
    if abs(w1) > eps:
        y1 = -(w0 / w1) * x_min - (b / w1)
        y2 = -(w0 / w1) * x_max - (b / w1)
        return (x_min, y1), (x_max, y2)
    # vertical line
    if abs(w0) <= eps:
        # Degenerate: both weights ~0; return None to skip drawing
        return None, None
    x_vert = -b / w0
    return (x_vert, None), (x_vert, None)


def plot_data_and_boundary(
    X: np.ndarray,
    y: Optional[np.ndarray],
    w: Optional[np.ndarray],
    out_path: str,
    title: str = "",
    show: bool = False,
):
    """Scatter 2D data (x1,x2) and draw decision boundary defined by w.

    - X: shape (n, 2)
    - y: optional integer labels 0/1 for coloring; if None, all points same color
    - w: weights including bias as last element; if None or not length 3, skip line
    - out_path: file path to save figure (PNG recommended)
    - title: figure title
    - show: if True, display the figure window (not recommended in headless runs)
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)

    if y is None:
        ax.scatter(X[:, 0], X[:, 1], s=18, alpha=0.8, edgecolor="k", linewidth=0.2)
    else:
        mask1 = y.astype(int) == 1
        mask0 = ~mask1
        ax.scatter(X[mask0, 0], X[mask0, 1], s=18, alpha=0.8, c="#1f77b4", label="class 0", edgecolor="k", linewidth=0.2)
        ax.scatter(X[mask1, 0], X[mask1, 1], s=18, alpha=0.8, c="#ff7f0e", label="class 1", edgecolor="k", linewidth=0.2)
        ax.legend(loc="best")

    # Draw decision boundary if possible
    if w is not None and len(w) >= 3:
        x_min, x_max = float(np.min(X[:, 0])), float(np.max(X[:, 0]))
        pad = 0.1 * (x_max - x_min if x_max > x_min else 1.0)
        x_min -= pad
        x_max += pad
        p1, p2 = _compute_boundary_points(w, x_min, x_max)
        if p1 is not None and p2 is not None:
            if p1[1] is None and p2[1] is None:
                # vertical line at x=p1[0]
                ax.axvline(p1[0], color="crimson", lw=2, ls="--", label="boundary")
            else:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="crimson", lw=2, ls="--", label="boundary")

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    if show:
        plt.show()
    plt.close(fig)
