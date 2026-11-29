"""
baselines.py

Symmetric baseline measures (Pearson correlation, Mutual Information)
and the orthogonality check that tests whether TE directional
asymmetry is explained by shared irradiance/weather coupling (approximated
via |Pearson r|) or is additional directional information.

Both DKASC and PVDAQ report this same check:
    corr(|Pearson r|, |TE asymmetry|) across all undirected pairs.
Weak/non-significant correlation supports the claim that TE asymmetry
is not simply an artifact of shared environmental forcing.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .information_theory import discretize, mutual_information


def compute_baselines(
    df: pd.DataFrame, n_bins: int = 6
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pearson correlation matrix and MI matrix (bits) for every ordered
    pair of columns. Both are symmetric by construction; MI is computed
    with the shared `information_theory.mutual_information`, NOT
    sklearn, so DKASC and PVDAQ use one MI implementation.
    """
    systems = df.columns.tolist()
    corr_mat = pd.DataFrame(0.0, index=systems, columns=systems)
    mi_mat = pd.DataFrame(0.0, index=systems, columns=systems)
    disc = {s: discretize(df[s].values, n_bins) for s in systems}

    for src in systems:
        for tgt in systems:
            if src == tgt:
                continue
            x, y = df[src].values, df[tgt].values
            # pearsonr raises/returns NaN for a constant series (zero
            # variance). Guard explicitly rather than letting a NaN
            # silently propagate into the orthogonality check.
            if np.std(x) == 0 or np.std(y) == 0:
                corr_mat.loc[src, tgt] = np.nan
            else:
                corr_mat.loc[src, tgt], _ = pearsonr(x, y)
            mi_mat.loc[src, tgt] = mutual_information(disc[src], disc[tgt])

    return corr_mat, mi_mat


def orthogonality_check(
    corr_mat: pd.DataFrame, te_val: pd.DataFrame
) -> Dict[str, float]:
    """Correlation between |Pearson r| and |TE asymmetry| across all
    undirected pairs. Returns a dict with r, p, and the underlying arrays'
    summary stats so callers don't need to recompute them.
    """
    systems = te_val.columns.tolist()
    pairs = list(combinations(systems, 2))

    abs_corr = np.array([abs(corr_mat.loc[s, t]) for s, t in pairs])
    abs_asym = np.array(
        [abs(te_val.loc[s, t] - te_val.loc[t, s]) for s, t in pairs]
    )

    r, p = pearsonr(abs_corr, abs_asym)
    return {
        "r": float(r),
        "p": float(p),
        "mean_abs_corr": float(abs_corr.mean()),
        "mean_abs_asym": float(abs_asym.mean()),
        "orthogonal": bool(abs(r) < 0.30),
        "n_pairs": len(pairs),
    }


def summary_stats(
    corr_mat: pd.DataFrame, mi_mat: pd.DataFrame, te_val: pd.DataFrame
) -> Dict[str, float]:
    """Mean values across all directed/undirected pairs, matching the
    'BASELINE COMPARISON' block printed in the original notebooks.
    """
    systems = te_val.columns.tolist()
    pairs = list(combinations(systems, 2))

    corr_v = np.array([abs(corr_mat.loc[s, t]) for s, t in pairs])
    mi_v = np.array([mi_mat.loc[s, t] for s, t in pairs])
    te_fwd = np.array([te_val.loc[s, t] for s, t in pairs])
    te_bwd = np.array([te_val.loc[t, s] for s, t in pairs])
    asym_v = np.array([abs(a - b) for a, b in zip(te_fwd, te_bwd)])

    mean_te = float(((te_fwd + te_bwd) / 2).mean())
    mean_asym = float(asym_v.mean())

    return {
        "mean_abs_pearson": float(corr_v.mean()),
        "mean_mi": float(mi_v.mean()),
        "mean_te": mean_te,
        "mean_abs_asym": mean_asym,
        "asym_pct_of_mean_te": (mean_asym / mean_te * 100) if mean_te else float("nan"),
    }
