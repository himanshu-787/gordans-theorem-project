# ============================================================
# utils.py — Shared utility functions
# Project : Gordan's Theorem of Alternatives
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os


# ── Directory helpers ─────────────────────────────────────

def ensure_dirs(*paths):
    """Create directories if they do not exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)


# ── Data loading ──────────────────────────────────────────

def load_data(csv_path: str):
    """
    Load the sample dataset from CSV.
    Returns X (N x 2) and y (N,) with labels in {+1, -1}.

    Parameters
    ----------
    csv_path : str
        Path to sample_data.csv

    Returns
    -------
    X : np.ndarray, shape (N, 2)
    y : np.ndarray, shape (N,)
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    X  = df[["x1", "x2"]].values.astype(float)
    y  = df["label"].values.astype(float)
    return X, y


def make_random_data(n_per_class: int = 10, seed: int = 0,
                     offset: float = 2.0):
    """
    Generate a linearly separable 2D dataset programmatically.
    Matches the dataset used in the notebook cells exactly.

    Parameters
    ----------
    n_per_class : int
        Number of points per class.
    seed : int
        Random seed for reproducibility.
    offset : float
        Class centre offset from origin.

    Returns
    -------
    X : np.ndarray, shape (2*n_per_class, 2)
    y : np.ndarray, shape (2*n_per_class,)
    """
    rng   = np.random.default_rng(seed)
    X_pos = rng.standard_normal((n_per_class, 2)) + offset
    X_neg = rng.standard_normal((n_per_class, 2)) - offset
    X     = np.vstack([X_pos, X_neg])
    y     = np.hstack([np.ones(n_per_class), -np.ones(n_per_class)])
    return X, y


# ── Gordan helpers ────────────────────────────────────────

def build_gordan_matrix(kind: str = "system_I_feasible"):
    """
    Return a hand-crafted matrix A for Gordan verification demos.

    Parameters
    ----------
    kind : str
        'system_I_feasible'  → A1: only System (I) Ax < 0 holds
        'system_II_feasible' → A2: only System (II) A^Ty=0 holds
        'random'             → random 4x3 matrix

    Returns
    -------
    A : np.ndarray
    label : str
    """
    if kind == "system_I_feasible":
        A     = np.array([[1., 2.], [3., 1.], [1., 1.]])
        label = "A1 — System (I) feasible"
    elif kind == "system_II_feasible":
        A     = np.array([[1., -1.], [-1., 1.]])
        label = "A2 — System (II) feasible"
    else:
        rng   = np.random.default_rng(7)
        A     = rng.standard_normal((4, 3))
        label = "A3 — Random 4x3"
    return A, label


# ── Printing helpers ──────────────────────────────────────

def print_header(title: str, width: int = 56):
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_kkt_check(name: str, value, ok: bool):
    """Print a single KKT condition check result."""
    status = "✓ holds" if ok else "✗ VIOLATED"
    print(f"  {name:<30} {status}")
    print(f"    value = {np.round(np.atleast_1d(value), 6)}")


# ── Plotting helpers ──────────────────────────────────────

def setup_plot_style():
    """Apply consistent academic plot style across all figures."""
    plt.rcParams.update({
        "figure.dpi"        : 120,
        "font.family"       : "serif",
        "axes.spines.top"   : False,
        "axes.spines.right" : False,
        "axes.grid"         : False,
    })


def plot_svm(X, y, w, b, sv_idx,
             save_path: str = None,
             title: str = "SVM — Maximum-Margin Hyperplane"):
    """
    Plot the SVM decision boundary, margin, data points,
    and circled support vectors.

    Parameters
    ----------
    X       : np.ndarray (N, 2)   — data matrix
    y       : np.ndarray (N,)     — labels {+1, -1}
    w       : np.ndarray (2,)     — weight vector
    b       : float               — bias
    sv_idx  : np.ndarray (k,)     — indices of support vectors
    save_path : str or None       — if given, save figure here
    title   : str                 — plot title
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6, 6))

    # Data points
    ax.scatter(X[y ==  1, 0], X[y ==  1, 1],
               c="#534AB7", s=50, label="Class +1", zorder=3)
    ax.scatter(X[y == -1, 0], X[y == -1, 1],
               c="#D85A30", s=50, label="Class -1", zorder=3)

    # Support vectors (circled)
    ax.scatter(X[sv_idx, 0], X[sv_idx, 1],
               s=180, facecolors="none", edgecolors="#1D9E75",
               linewidths=2, zorder=4, label="Support vectors")

    # Decision boundary + margins
    x1_vals = np.linspace(X[:, 0].min() - 0.5,
                          X[:, 0].max() + 0.5, 200)

    def hp(x1, offset=0):
        return (-w[0] * x1 - b + offset) / w[1]

    ax.plot(x1_vals, hp(x1_vals,  0), "k-",  lw=2,   label="Decision boundary")
    ax.plot(x1_vals, hp(x1_vals,  1), "--",  lw=1.2, color="#1D9E75", label="Margin")
    ax.plot(x1_vals, hp(x1_vals, -1), "--",  lw=1.2, color="#1D9E75")
    ax.fill_between(x1_vals, hp(x1_vals, -1), hp(x1_vals, 1),
                    alpha=0.08, color="#1D9E75")

    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()

    if save_path:
        ensure_dirs(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved → {save_path}")

    plt.show()
    return fig, ax


def plot_lp_feasible_region(c, A, b, x_opt,
                             save_path: str = None):
    """
    Plot the feasible region and optimal point for a 2-variable LP.

    Parameters
    ----------
    c      : np.ndarray (2,)   — objective coefficients
    A      : np.ndarray (m,2)  — constraint matrix  (Ax >= b)
    b      : np.ndarray (m,)   — RHS
    x_opt  : np.ndarray (2,)   — optimal primal solution
    save_path : str or None
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(5, 4))

    x1v = np.linspace(0, 4, 300)

    # Constraint 1: x1 + x2 <= 4  (stored as -x1 -x2 >= -4)
    ax.plot(x1v, 4 - x1v, "--", color="#534AB7",
            lw=1.2, label=r"$x_1+x_2=4$")
    ax.axvline(3, color="#1D9E75", lw=1.2,
               linestyle="--", label=r"$x_1=3$")

    # Feasible region shading
    x2_feas = np.clip(np.minimum(4 - x1v, 10), 0, 10)
    mask    = x1v <= 3
    ax.fill_between(x1v[mask], 0, x2_feas[mask],
                    alpha=0.15, color="#534AB7", label="Feasible region")

    # Objective contours
    for val in [-2, -3, -4, -5]:
        ax.plot(x1v, (-val - x1v) / 2,
                color="#D85A30", lw=0.6, alpha=0.4)
    ax.plot(x1v, (5 - x1v) / 2, color="#D85A30",
            lw=1.6, label=r"Optimal: $-x_1-2x_2=-5$")

    # Optimal point
    ax.scatter(*x_opt, zorder=5, s=80, color="#D85A30")
    ax.annotate(r"$x^*=(3,1)$", xy=x_opt,
                xytext=(2.1, 1.5), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8))

    ax.set_xlim(0, 4); ax.set_ylim(0, 5)
    ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
    ax.set_title("LP feasible region & optimal point\n"
                 "(Gordan → strong duality → gap = 0)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()

    if save_path:
        ensure_dirs(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved → {save_path}")

    plt.show()
    return fig, ax