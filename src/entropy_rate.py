"""
entropy_rate.py

Per-system Markov entropy rate -- a complexity signal complementary
to cross-system TE. Unlike TE, this looks at one system's own state
transitions over time.

    H_inf = -sum_i pi_i * sum_j T_ij * log2(T_ij)

where T is the estimated first-order Markov transition matrix and pi
is its stationary distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .information_theory import discretize


def markov_entropy_rate(disc: np.ndarray, order: int = 1) -> float:
    """Entropy rate of a discretized sequence under a first-order Markov
    model. `order` is currently only implemented for 1 (kept as a
    parameter for interface stability / future extension).
    """
    n = int(disc.max()) + 1
    T = np.zeros((n, n))
    for t in range(order, len(disc)):
        T[disc[t - order], disc[t]] += 1
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    T /= row_sums

    eigvals, eigvecs = np.linalg.eig(T.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    pi = np.abs(np.real(eigvecs[:, idx]))
    pi /= pi.sum()

    hr = 0.0
    for i in range(n):
        row = T[i]
        mask = row > 1e-12
        if mask.any():
            hr -= pi[i] * (row[mask] * np.log2(row[mask])).sum()
    return max(0.0, float(hr))


def rolling_entropy_rate(
    series: pd.Series,
    window_days: int = 14,
    resample: str = "15min",
    n_bins: int = 6,
    order: int = 1,
) -> pd.Series:
    """Rolling Markov entropy rate over `window_days`-wide windows,
    advanced one day at a time.
    """
    steps_per_day = int(pd.Timedelta("1D") / pd.Timedelta(resample))
    window = window_days * steps_per_day
    disc = discretize(series, n_bins)

    rates, times = [], []
    for start in range(0, len(disc) - window, steps_per_day):
        chunk = disc[start:start + window]
        try:
            hr = markov_entropy_rate(chunk, order)
        except Exception:
            hr = np.nan
        rates.append(hr)
        times.append(series.index[start + window // 2])

    return pd.Series(rates, index=times, name=series.name)
