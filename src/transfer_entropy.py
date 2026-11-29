"""Discrete TE with contiguous, timestamp-verified lag transitions.

Quantiles are fitted on each full input series (on each class subset for
fault analysis), as in the original implementation. A transition contributes
only when all intervening observations are one sampling interval apart.
The source is permuted over the same full sequence for the shuffle null;
the observed and null estimates use exactly the same transition mask.

``lag_mode='observation'`` is retained ONLY to isolate the labeling change.
It must not be used for final elapsed-time results.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .information_theory import H_cond, discretize


def transition_mask(timestamps, lag: int, interval: str = "15min",
                    lag_mode: str = "elapsed", n_rows: int | None = None) -> np.ndarray:
    """Mask positional candidates [i -> i+lag], excluding gap crossings.

    Requiring every intervening step also prevents jumping over removed class
    labels or a missing interior observation at lags greater than one.
    """
    if not isinstance(lag, (int, np.integer)) or isinstance(lag, bool) or lag < 1:
        raise ValueError("lag must be a positive integer")
    if lag_mode not in {"elapsed", "observation"}:
        raise ValueError("lag_mode must be 'elapsed' or 'observation'")
    if n_rows is None:
        if timestamps is None:
            raise ValueError("timestamps or n_rows is required")
        n_rows = len(timestamps)
    if n_rows <= lag:
        raise ValueError("Not enough observations for this lag")
    if timestamps is not None and len(timestamps) != n_rows:
        raise ValueError("timestamps and signal lengths differ")
    if lag_mode == "observation":
        return np.ones(n_rows - lag, dtype=bool)
    if not isinstance(timestamps, pd.DatetimeIndex):
        raise ValueError("Elapsed-time TE requires a pandas DatetimeIndex")
    if timestamps.hasnans or not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be finite, unique, and increasing")
    step = pd.Timedelta(interval)
    if step <= pd.Timedelta(0):
        raise ValueError("interval must be positive")
    bad_steps = np.asarray(timestamps[1:] - timestamps[:-1] != step, dtype=int)
    cumulative = np.r_[0, np.cumsum(bad_steps)]
    return (cumulative[lag:] - cumulative[:-lag]) == 0


def transition_summary(timestamps, lag=1, interval="15min", lag_mode="elapsed") -> dict:
    mask = transition_mask(timestamps, lag, interval, lag_mode)
    return {"daytime_rows": len(timestamps), "candidate_transitions": len(mask),
            "valid_transitions": int(mask.sum()),
            "excluded_transitions": int((~mask).sum()),
            "lag_steps": lag, "lag_mode": lag_mode,
            "sampling_interval": str(interval)}


def _prepare(x, y, lag, n_bins, timestamps, interval, lag_mode):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x and y must be equal-length one-dimensional signals")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Signals must be finite; handle missing data before TE")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("n_bins must be an integer >= 2")
    mask = transition_mask(timestamps, lag, interval, lag_mode, len(x))
    if not mask.any():
        raise ValueError("No valid contiguous transitions remain for this lag")
    return discretize(x, n_bins), discretize(y, n_bins), mask


def _te_discrete(xd, yd, lag, mask):
    yt, yp, xp = yd[lag:][mask], yd[:-lag][mask], xd[:-lag][mask]
    n = max(int(xd.max()), int(yd.max())) + 1
    return max(0.0, float(H_cond(yt, yp) - H_cond(yt, yp * n + xp)))


def transfer_entropy(x, y, lag=1, n_bins=6, *, timestamps=None,
                     interval="15min", lag_mode="elapsed") -> float:
    xd, yd, mask = _prepare(x, y, lag, n_bins, timestamps, interval, lag_mode)
    return _te_discrete(xd, yd, lag, mask)


@dataclass
class TESignificanceResult:
    observed: float
    pval: float
    significant: bool
    n_shuffle: int
    n_transitions: int


def te_significance(x, y, lag=1, n_bins=6, n_shuffle=100, alpha=0.05,
                    rng=None, *, timestamps=None, interval="15min",
                    lag_mode="elapsed") -> TESignificanceResult:
    if not isinstance(n_shuffle, (int, np.integer)) or n_shuffle < 1:
        raise ValueError("n_shuffle must be a positive integer")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if rng is None:
        rng = np.random.default_rng()
    xd, yd, mask = _prepare(x, y, lag, n_bins, timestamps, interval, lag_mode)
    obs = _te_discrete(xd, yd, lag, mask)
    nulls = np.empty(n_shuffle)
    # Quantile labels are invariant under permutation: fit once, then permute
    # labels. This preserves the original null while avoiding repeated qcut.
    for i in range(n_shuffle):
        xs = xd.copy()
        rng.shuffle(xs)
        nulls[i] = _te_discrete(xs, yd, lag, mask)
    pval = float((np.sum(nulls >= obs) + 1) / (n_shuffle + 1))
    sig = bool(obs > np.percentile(nulls, (1 - alpha) * 100))
    return TESignificanceResult(obs, pval, sig, n_shuffle, int(mask.sum()))


def build_te_matrix(df, lag=1, n_bins=6, n_shuffle=100, alpha=0.05,
                    seed=42, verbose=True, *, interval="15min", lag_mode="elapsed"):
    """Return TE, percentile significance mask, corrected p-values, asymmetry."""
    if len(df.columns) < 2 or not df.columns.is_unique:
        raise ValueError("At least two uniquely named systems are required")
    audit = transition_summary(df.index, lag, interval, lag_mode)
    if not audit["valid_transitions"]:
        raise ValueError("No valid contiguous transitions remain for this lag")
    rng = np.random.default_rng(seed)
    systems = df.columns.tolist()
    te_val = pd.DataFrame(0.0, index=systems, columns=systems)
    te_sig = pd.DataFrame(False, index=systems, columns=systems)
    te_pval = pd.DataFrame(1.0, index=systems, columns=systems)
    pairs = [(s, t) for s in systems for t in systems if s != t]
    if verbose:
        print(f"  Computing TE: {len(pairs)} pairs, {n_shuffle} shuffles; "
              f"{audit['valid_transitions']}/{audit['candidate_transitions']} valid transitions", flush=True)
    for k, (src, tgt) in enumerate(pairs):
        result = te_significance(df[src].values, df[tgt].values, lag, n_bins,
                                 n_shuffle, alpha, rng, timestamps=df.index,
                                 interval=interval, lag_mode=lag_mode)
        te_val.loc[src, tgt] = result.observed
        te_sig.loc[src, tgt] = result.significant
        te_pval.loc[src, tgt] = result.pval
        if verbose and ((k + 1) % 10 == 0 or k + 1 == len(pairs)):
            print(f"    {k+1}/{len(pairs)} pairs complete", flush=True)
    if verbose:
        print(f"  Significant: {int(te_sig.values.sum())}/{len(pairs)}", flush=True)
    return te_val, te_sig, te_pval, te_val - te_val.T
