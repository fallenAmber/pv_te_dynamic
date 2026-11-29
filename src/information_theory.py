"""
information_theory.py

Core discretization and Shannon information-theoretic building blocks,
shared by every downstream measure (TE, MI, Markov entropy rate) and
by both the DKASC and PVDAQ pipelines.

    Shannon Entropy      H(X)    = -sum_x p(x) log2 p(x)
    Conditional Entropy  H(Y|X)  = H(X,Y) - H(X)
    Mutual Information   MI(X;Y) = H(Y) - H(Y|X)

These are intentionally simple, dependency-light implementations
(numpy + scipy.stats.entropy) rather than sklearn. sklearn's
`mutual_info_score` is NOT used anywhere in this package -- both
DKASC and PVDAQ call `mutual_information()` below (see baselines.py),
so there is exactly one MI implementation shared by both sites.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import entropy as sp_entropy


def discretize(series: np.ndarray | pd.Series, n_bins: int = 6) -> np.ndarray:
    """Equal-frequency (quantile) discretization into {0, ..., n_bins-1}.

    Quantile binning is used (rather than equal-width) because PR
    distributions can be skewed during faults or sensor artifacts;
    equal-frequency bins keep empirical probability estimates stable.
    NaNs produced by `duplicates="drop"` collapsing bins are filled
    with 0, matching the original DKASC/PVDAQ notebooks.
    """
    s = pd.Series(series)
    out = pd.qcut(s, q=n_bins, labels=False, duplicates="drop")
    return out.fillna(0).astype(int).values


def H(x: np.ndarray) -> float:
    """Shannon entropy of a discrete sequence, in bits."""
    _, counts = np.unique(x, return_counts=True)
    return float(sp_entropy(counts / counts.sum(), base=2))


def H_joint(x: np.ndarray, y: np.ndarray) -> float:
    """Joint Shannon entropy H(X, Y) of two discrete sequences of equal length."""
    n = max(int(x.max()), int(y.max())) + 1
    pairs = x.astype(np.int64) * n + y.astype(np.int64)
    _, counts = np.unique(pairs, return_counts=True)
    return float(sp_entropy(counts / counts.sum(), base=2))


def H_cond(y: np.ndarray, x: np.ndarray) -> float:
    """Conditional entropy H(Y|X) = H(X,Y) - H(X)."""
    return H_joint(x, y) - H(x)


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Mutual information MI(X;Y) = H(Y) - H(Y|X), in bits. Symmetric."""
    return H(y) - H_cond(y, x)
