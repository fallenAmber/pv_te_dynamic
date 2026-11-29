"""
multiple_comparisons.py

Addresses a real gap: the shuffle test (transfer_entropy.py) corrects
each edge's p-value for finite-permutation bias, but does not correct
for running 132 (DKASC) or 20 (PVDAQ) simultaneous tests. Running many
tests at alpha=0.05 inflates the expected number of false positives
(~6.6 for DKASC, ~1 for PVDAQ, under a global null). This module adds
Benjamini-Hochberg FDR correction as a second, explicit significance
layer -- it does NOT replace the per-edge test in transfer_entropy.py,
it is applied on top of it.

This is a post-processing step on already-computed p-values: it does
NOT require re-running the shuffle test, so it costs nothing to apply
retroactively to existing TE_pvalues.csv / pvdaq_TE_pvalues.csv output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FDRResult:
    q_values: pd.DataFrame       # same shape as input p-value matrix
    significant_fdr: pd.DataFrame  # boolean mask at the given alpha
    n_tests: int
    n_significant_uncorrected: int
    n_significant_fdr: int


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Standard BH step-up procedure. Returns (q_values, significant_mask),
    both in the original order of `pvals`.
    """
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]

    q_ranked = ranked * n / (np.arange(1, n + 1))
    # enforce monotonicity (q-values must be non-decreasing when sorted
    # by rank descending) -- standard BH correction step
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0, 1)

    q_values = np.empty(n)
    q_values[order] = q_ranked
    significant = q_values < alpha
    return q_values, significant


def apply_fdr_to_te_matrix(te_pval: pd.DataFrame, alpha: float = 0.05) -> FDRResult:
    """Apply BH-FDR correction across all off-diagonal directed pairs in
    a TE p-value matrix (as saved by build_te_matrix / TE_pvalues.csv).
    """
    systems = te_pval.columns.tolist()
    mask_off_diag = ~np.eye(len(systems), dtype=bool)

    flat_pvals = te_pval.values[mask_off_diag]
    q_flat, sig_flat = benjamini_hochberg(flat_pvals, alpha)

    q_values = pd.DataFrame(1.0, index=systems, columns=systems)
    significant_fdr = pd.DataFrame(False, index=systems, columns=systems)
    q_values.values[mask_off_diag] = q_flat
    significant_fdr.values[mask_off_diag] = sig_flat

    n_sig_uncorrected = int((flat_pvals < alpha).sum())
    n_sig_fdr = int(sig_flat.sum())

    return FDRResult(
        q_values=q_values,
        significant_fdr=significant_fdr,
        n_tests=len(flat_pvals),
        n_significant_uncorrected=n_sig_uncorrected,
        n_significant_fdr=n_sig_fdr,
    )
