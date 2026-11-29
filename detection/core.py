"""Phase 5 detector: local score, weather regimes, weather-stratified null, alarms.

Every method produces a raw score array l[t, i] (T windows x N nodes; N = 1 for site-level
methods). The SAME regime assignment, stratified null and alarm rules are then applied to all
methods, so their alarm streams are comparable. Thresholds kappa, m, q, the horizon H and the
regime definition are chosen in Phase 6 on development data with one rule for all methods.

Local score (proposed method), between windows t-1 and t (consecutive windows, 7 days apart):
    l_i(t) = sum over c of robust_z( |c_i(t) - c_i(t-1)| ),
    c in {in-degree, out-degree, in-strength, out-strength}, plus incident-edge turnover.
Each component is standardized by its node's median and MAD over event-free development windows;
equal weights, not tuned.

Stratified null: windows are assigned to weather regimes; from event-free development windows,
each node's mean and SD of l within each regime are estimated by moving-block bootstrap; then
    s_i(t) = (l_i(t) - mu_{i, r(t)}) / sigma_{i, r(t)}.

Alarms:
    local alarm for node i at t: s_i > kappa for m consecutive windows ending at t, while fewer than
    q other nodes exceed kappa at t;
    site-wide alarm at t: at least q nodes exceed kappa at t.
Site-level methods (N = 1) raise a site-wide alarm when s > kappa for m consecutive windows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from networks.metrics import incident_turnover, node_metrics


# ---------- window bookkeeping ----------

def consecutive(end: pd.DatetimeIndex, step_days: int) -> np.ndarray:
    """True at t when window t-1 exists and ends exactly step_days earlier."""
    ok = np.zeros(len(end), dtype=bool)
    ok[1:] = (end[1:] - end[:-1]).days == step_days
    return ok


def event_free_mask(end: pd.DatetimeIndex, events: pd.DataFrame, window_days: int) -> np.ndarray:
    """False for windows whose span (or the previous window's span) overlaps any event that
    touches the network (nodes_affected not empty), planned or not."""
    ev = events[events["nodes_affected"].fillna("") != ""]
    free = np.ones(len(end), dtype=bool)
    span_start = end - pd.Timedelta(days=window_days - 1 + 7)       # include window t-1
    for _, e in ev.iterrows():
        s = pd.Timestamp(e["start_time"]).normalize()
        f = pd.Timestamp(e["end_time"]).normalize() if isinstance(e["end_time"], str) and e["end_time"] else s
        free &= ~((span_start <= f) & (end >= s))
    return free


def robust_standardize(x: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 MAD) per column, using rows in base_mask."""
    b = x[base_mask]
    med = np.nanmedian(b, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(b - med), axis=0)
    floor = np.nanmedian(mad[mad > 0]) if np.any(mad > 0) else 1.0
    return (x - med) / np.where(mad > 0, mad, floor)


# ---------- raw scores ----------

def local_score(A: np.ndarray, W: np.ndarray, cons: np.ndarray, base_mask: np.ndarray,
                components: tuple[str, ...] = ("in_degree", "out_degree", "in_strength", "out_strength", "turnover")
                ) -> np.ndarray:
    nm = node_metrics(A, W)
    nm["turnover"] = incident_turnover(A, 1)
    total = np.zeros(A.shape[:2])
    for c in components:
        x = nm[c]
        d = np.full_like(x, np.nan, dtype=float)
        if c == "turnover":
            d[1:] = x[1:]
        else:
            d[1:] = np.abs(x[1:] - x[:-1])
        d[~cons] = np.nan
        total += robust_standardize(d, base_mask & cons)
    return total


def pairwise_delta_score(Wraw: np.ndarray, cons: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
    """Prior-pipeline style: change in individual directed TE values. Each pair's |dTE| is
    standardized over event-free development windows; node score = max over its incident pairs."""
    T, N, _ = Wraw.shape
    d = np.full((T, N * N), np.nan)
    d[1:] = np.abs(Wraw[1:] - Wraw[:-1]).reshape(T - 1, N * N)
    d[~cons] = np.nan
    off = ~np.eye(N, dtype=bool).ravel()
    z = np.full_like(d, np.nan)
    z[:, off] = robust_standardize(d[:, off], base_mask & cons)
    z = z.reshape(T, N, N)
    out = np.full((T, N), np.nan)
    with np.errstate(all="ignore"):
        for t in np.flatnonzero(np.isfinite(z.reshape(T, -1)).any(1)):
            out[t] = np.fmax(np.nanmax(z[t], axis=1), np.nanmax(z[t], axis=0))
    return out


def graph_distance_score(Weff: np.ndarray, A: np.ndarray, cons: np.ndarray) -> np.ndarray:
    """Generic benchmark: Frobenius distance between consecutive masked effective-weight matrices. (T, 1)."""
    M = np.where(A, np.nan_to_num(Weff), 0.0)
    d = np.full(len(M), np.nan)
    d[1:] = np.sqrt(((M[1:] - M[:-1]) ** 2).sum((1, 2)))
    d[~cons] = np.nan
    return d[:, None]


# ---------- regimes and stratified null ----------

REGIME_FEATURES = ("kt_sd", "kt_mean", "dfrac_mean")


def window_weather(end: pd.DatetimeIndex, master: pd.DataFrame, window_days: int) -> pd.DataFrame:
    rows = []
    for e in end:
        sl = master.loc[e - pd.Timedelta(days=window_days - 1): e + pd.Timedelta(hours=23, minutes=59)]
        rows.append({"kt_sd": sl["kt"].std(), "kt_mean": sl["kt"].mean(), "dfrac_mean": sl["dfrac"].mean()})
    return pd.DataFrame(rows, index=end)


def assign_regimes(weather: pd.DataFrame, feature: str, n_regimes: int, dev_mask: np.ndarray) -> np.ndarray:
    """Regime 0..n-1 by quantiles of `feature` over development windows."""
    edges = np.nanquantile(weather[feature].to_numpy()[dev_mask], np.linspace(0, 1, n_regimes + 1)[1:-1])
    return np.searchsorted(edges, weather[feature].to_numpy(), side="right")


def block_bootstrap_stats(x: np.ndarray, block: int, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Moving-block bootstrap estimates of the mean and SD of a 1-D series (NaNs dropped)."""
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    block = min(block, len(x))
    n_blocks = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block + 1, size=(n_boot, n_blocks))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :len(x)]
    s = x[idx]
    return float(s.mean(1).mean()), float(s.std(1, ddof=1).mean())


@dataclass
class Null:
    mu: np.ndarray       # (n_regimes, N)
    sigma: np.ndarray    # (n_regimes, N)


def fit_null(l: np.ndarray, regimes: np.ndarray, base_mask: np.ndarray, n_regimes: int,
             block: int, n_boot: int, rng: np.random.Generator) -> Null:
    N = l.shape[1]
    mu, sd = np.full((n_regimes, N), np.nan), np.full((n_regimes, N), np.nan)
    for r in range(n_regimes):
        k = base_mask & (regimes == r)
        for i in range(N):
            mu[r, i], sd[r, i] = block_bootstrap_stats(l[k, i], block, n_boot, rng)
    # a regime with too few event-free windows falls back to the node's all-regime estimate
    for i in range(N):
        m_all, s_all = block_bootstrap_stats(l[base_mask, i], block, n_boot, rng)
        mu[np.isnan(mu[:, i]), i] = m_all
        sd[np.isnan(sd[:, i]) | (sd[:, i] <= 0), i] = s_all
    return Null(mu, sd)


def standardize(l: np.ndarray, regimes: np.ndarray, null: Null) -> np.ndarray:
    return (l - null.mu[regimes]) / null.sigma[regimes]


# ---------- alarms ----------

def run_length(x: np.ndarray) -> np.ndarray:
    """Number of consecutive True values ending at each t (per column)."""
    out = np.zeros(x.shape, dtype=int)
    for t in range(len(x)):
        out[t] = np.where(x[t], (out[t - 1] if t else 0) + 1, 0)
    return out


def alarms(s: np.ndarray, end: pd.DatetimeIndex, method: str, kappa: float, m: int, q: int) -> pd.DataFrame:
    """Common alarm format: one row per alarm, columns method, time, type, node_index, score."""
    above = np.nan_to_num(s, nan=-np.inf) > kappa
    runs = run_length(above)
    rows = []
    if s.shape[1] == 1:
        for t in np.flatnonzero(runs[:, 0] >= m):
            rows.append((method, end[t], "site", -1, float(s[t, 0])))
    else:
        n_above = above.sum(1)
        for t in range(len(s)):
            if n_above[t] >= q:
                rows.append((method, end[t], "site", -1, float(np.nanmax(s[t]))))
            else:
                for i in np.flatnonzero(runs[t] >= m):
                    rows.append((method, end[t], "local", int(i), float(s[t, i])))
    return pd.DataFrame(rows, columns=["method", "time", "type", "node_index", "score"])
