"""Partial-correlation network for one window, built to match the conditional TE network.

Each node series is regressed on the same conditioning variables (quadratic in z, with
interactions) within the window; the residuals are correlated pairwise (lag 0, undirected).
Significance uses the same day-block derangement surrogates as TE: one series' residual days
are permuted with no day kept in place, time of day preserved. Two-sided test on |r|;
BH across the N(N-1)/2 pairs. Weight = |r| minus the surrogate mean of |r|.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from te.estimator import benjamini_hochberg, derangements


def design(z: np.ndarray) -> np.ndarray:
    z = (z - z.mean(0)) / np.where(z.std(0) > 0, z.std(0), 1)
    cols = [np.ones(len(z)), *z.T, *(z ** 2).T]
    for a in range(z.shape[1]):
        for b in range(a + 1, z.shape[1]):
            cols.append(z[:, a] * z[:, b])
    return np.column_stack(cols)


def residuals(values: np.ndarray, z: np.ndarray | None) -> np.ndarray:
    if z is None:
        return values - values.mean(0)
    X = design(z)
    beta, *_ = np.linalg.lstsq(X, values, rcond=None)
    return values - X @ beta


@dataclass
class PCResult:
    r: np.ndarray
    w_eff: np.ndarray
    sur_mean: np.ndarray
    pval: np.ndarray
    adj: np.ndarray
    n_rows: int


def _corr_masked(a: np.ndarray, b: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis using only entries where ok is True.
    a: (B, R), b: (R, N), ok: (B, R) -> (B, N)."""
    w = ok.astype(float)
    n = w.sum(1, keepdims=True)
    a = np.where(ok, a, 0.0)
    ma = a.sum(1, keepdims=True) / n
    mb = (w @ b) / n
    sab = (a * w) @ b / n - ma * mb
    saa = (a ** 2 * w).sum(1, keepdims=True) / n - ma ** 2
    sbb = (w @ b ** 2) / n - mb ** 2
    return sab / np.sqrt(saa * sbb)


def analyse_window_pc(values: np.ndarray, z: np.ndarray | None, timestamps, n_surrogates: int,
                      fdr_q: float, rng: np.random.Generator, step_minutes: int = 15,
                      batch: int = 500) -> PCResult:
    ts = pd.DatetimeIndex(timestamps)
    res = residuals(values, z)
    R, N = res.shape
    r = np.corrcoef(res.T)
    np.fill_diagonal(r, np.nan)

    day = (ts.normalize() - ts.normalize().min()).days.to_numpy()
    slot = ((ts - ts.normalize()).total_seconds().to_numpy() // (step_minutes * 60)).astype(np.int64)
    D, S = day.max() + 1, slot.max() + 1
    grid = np.full((D, S, N), np.nan)
    grid[day, slot] = res

    perms = derangements(D, n_surrogates, rng)
    exceed = np.zeros((N, N))
    ssum = np.zeros((N, N))
    for s0 in range(0, n_surrogates, batch):
        P = perms[s0:s0 + batch]
        sur_all = grid[P[:, day], slot[None, :], :]          # (B, R, N)
        for i in range(N):
            a = sur_all[:, :, i]
            ok = np.isfinite(a)
            rs = np.abs(_corr_masked(a, res, ok))             # (B, N)
            exceed[i] += (rs >= np.abs(r[i])[None] - 1e-12).sum(0)
            ssum[i] += rs.sum(0)
    # symmetric test: pair (i, j) uses source i deranged; average the two directions' p-values
    p_dir = (1 + exceed) / (n_surrogates + 1)
    p = 0.5 * (p_dir + p_dir.T)
    smean = 0.5 * (ssum + ssum.T) / n_surrogates
    np.fill_diagonal(p, np.nan)
    iu = np.triu_indices(N, 1)
    rej = np.zeros((N, N), dtype=bool)
    rej[iu] = benjamini_hochberg(p[iu], fdr_q)
    rej = rej | rej.T
    return PCResult(r, np.abs(r) - smean, smean, p, rej, R)
