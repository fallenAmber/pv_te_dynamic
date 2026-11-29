"""Plug-in conditional transfer entropy for all ordered pairs in one window.

Specification (n indexes 15-minute samples, first-order Markov, lag 1):

    TE_{i->j|Z} = I( x_i(n) ; x_j(n+1) | x_j(n), z(n+1) [, z(n) | temp(n+1)] )

estimated only on valid transitions (row n+1 is 15 minutes after row n, same day),
with equal-frequency bins fitted within the window.

Significance: source surrogates by day-block derangement. The source's days are
permuted with no day kept in place; time of day is preserved, so the source keeps
its diurnal shape while its alignment with the target and z is broken. Target and
z stay fixed. p = (1 + #{surrogate >= observed}) / (S + 1). Effective TE =
observed - mean(surrogates). Benjamini-Hochberg across the N(N-1) pairs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

LOG2 = np.log(2.0)


def equal_freq_codes(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency codes 0..n_bins-1 from average ranks (ties share a bin)."""
    x = np.asarray(x, dtype=float)
    r = rankdata(x, method="average")
    return np.clip(np.floor((r - 0.5) / len(x) * n_bins), 0, n_bins - 1).astype(np.int64)


def cmi_from_counts(counts: np.ndarray) -> np.ndarray:
    """Plug-in I(X;Y|C) in bits from counts shaped (..., C, Y, X)."""
    counts = counts.astype(float)
    n = counts.sum(axis=(-3, -2, -1), keepdims=True)
    n_c = counts.sum(axis=(-2, -1), keepdims=True)
    n_cy = counts.sum(axis=-1, keepdims=True)
    n_cx = counts.sum(axis=-2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = counts * np.log(counts * n_c / (n_cy * n_cx))
    term = np.where(counts > 0, term, 0.0)
    return term.sum(axis=(-3, -2, -1)) / n[..., 0, 0, 0] / LOG2


@dataclass
class WindowData:
    """Coded data for one window. Arrays are over transitions (rows n with a valid n+1)."""
    x_now: np.ndarray        # (T, N) source/target codes at n
    x_next: np.ndarray       # (T, N) target codes at n+1
    z_code: np.ndarray       # (T,) combined conditioning code (0 when unconditional)
    n_z: int                 # number of z states
    day: np.ndarray          # (T,) day index 0..D-1 of row n
    slot: np.ndarray         # (T,) time-of-day slot of row n
    grid: np.ndarray         # (D, n_slots, N) codes at every retained sample, -1 where absent
    n_bins: int
    x_src: np.ndarray | None = None   # (T, N) source codes at n + 1 - lag; None means x_now (lag 1)

    def source(self) -> np.ndarray:
        return self.x_now if self.x_src is None else self.x_src


def build_window(values: np.ndarray, z: np.ndarray | None, timestamps, valid_transition: np.ndarray,
                 n_bins: int, step_minutes: int = 15, lag: int = 1) -> WindowData:
    """values: (R, N) node signal for the R retained rows of the window, in time order.
    z: (R, m) conditioning variables or None. The window's own rows define the bins.
    Conditioning columns are binned with n_bins each and combined into one code at n+1,
    except columns named in the caller as 'lagged', which the caller passes already shifted."""
    import pandas as pd

    ts = pd.DatetimeIndex(timestamps)
    R, N = values.shape
    codes = np.column_stack([equal_freq_codes(values[:, k], n_bins) for k in range(N)])
    rows = np.flatnonzero(valid_transition[:-1])
    if lag > 1:   # source at n + 1 - lag: need an unbroken chain of lag - 1 earlier transitions
        vt = np.asarray(valid_transition, dtype=bool)
        chain = np.ones(len(vt), dtype=bool)
        for d in range(1, lag):
            prev = np.zeros(len(vt), dtype=bool)
            prev[d:] = vt[:-d]
            chain &= prev
        rows = rows[chain[rows]]
    if z is not None:
        z = np.asarray(z, dtype=float).reshape(R, -1)
        ok = np.isfinite(z).all(axis=1)
        rows = rows[ok[rows + 1]]
        zc = np.zeros(R, dtype=np.int64)
        for k in range(z.shape[1]):
            col = np.where(np.isfinite(z[:, k]), z[:, k], np.nanmedian(z[:, k]))
            zc = zc * n_bins + equal_freq_codes(col, n_bins)
        z_code, n_z = zc[rows + 1], n_bins ** z.shape[1]
    else:
        z_code, n_z = np.zeros(len(rows), dtype=np.int64), 1

    day_id = (ts.normalize() - ts.normalize().min()).days.to_numpy()
    slot = ((ts - ts.normalize()).total_seconds().to_numpy() // (step_minutes * 60)).astype(np.int64)
    D, S = day_id.max() + 1, slot.max() + 1
    grid = np.full((D, S, N), -1, dtype=np.int64)
    grid[day_id, slot] = codes
    src_rows = rows - (lag - 1)
    return WindowData(codes[rows], codes[rows + 1], z_code, n_z, day_id[src_rows], slot[src_rows], grid, n_bins,
                      None if lag == 1 else codes[src_rows])


def _pair_counts(src: np.ndarray, weight: np.ndarray | None, c: np.ndarray, y: np.ndarray,
                 n_c: int, b: int, lead_shape: tuple) -> np.ndarray:
    """Counts (lead..., C, Y, X). src has shape lead_shape + (T,)."""
    n_lead = int(np.prod(lead_shape))
    off = np.arange(n_lead).reshape(lead_shape + (1,))
    idx = ((off * n_c + c) * b + y) * b + src
    cnt = np.bincount(idx.ravel(), weights=None if weight is None else weight.ravel(),
                      minlength=n_lead * n_c * b * b)
    return cnt.reshape(lead_shape + (n_c, b, b))


def te_matrix(w: WindowData) -> np.ndarray:
    """Observed TE (bits) for all ordered pairs; diagonal NaN. out[i, j] = TE_{i->j}."""
    T, N = w.x_now.shape
    b, out = w.n_bins, np.full((N, N), np.nan)
    for j in range(N):
        src_idx = [i for i in range(N) if i != j]
        c = w.x_now[:, j] * w.n_z + w.z_code
        cnt = _pair_counts(w.source()[:, src_idx].T, None, c, w.x_next[:, j], b * w.n_z, b, (N - 1,))
        out[src_idx, j] = cmi_from_counts(cnt)
    return out


def derangements(n_days: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """n_perm random permutations of range(n_days) with no fixed points."""
    out = np.empty((n_perm, n_days), dtype=np.int64)
    k = 0
    while k < n_perm:
        p = rng.permuted(np.tile(np.arange(n_days), (2 * (n_perm - k) + 4, 1)), axis=1)
        p = p[(p != np.arange(n_days)).all(axis=1)]
        take = min(len(p), n_perm - k)
        out[k:k + take] = p[:take]
        k += take
    return out


def surrogate_te(w: WindowData, n_surrogates: int, rng: np.random.Generator,
                 batch: int = 256) -> np.ndarray:
    """Surrogate TE, shape (S, N, N): source days deranged, target and z fixed.
    A surrogate row whose deranged source sample does not exist is dropped for that surrogate."""
    T, N = w.x_now.shape
    D = w.grid.shape[0]
    b = w.n_bins
    perms = derangements(D, n_surrogates, rng)
    out = np.full((n_surrogates, N, N), np.nan)
    for s0 in range(0, n_surrogates, batch):
        P = perms[s0:s0 + batch]                                   # (B, D)
        B = len(P)
        sur_day = P[:, w.day]                                      # (B, T)
        src_all = w.grid[sur_day, w.slot[None, :], :]               # (B, T, N)
        for j in range(N):
            src_idx = [i for i in range(N) if i != j]
            src = np.moveaxis(src_all[:, :, src_idx], 2, 1)         # (B, N-1, T)
            ok = src >= 0
            c = w.x_now[:, j] * w.n_z + w.z_code
            cnt = _pair_counts(np.where(ok, src, 0), ok.astype(float), c, w.x_next[:, j],
                               b * w.n_z, b, (B, N - 1))
            out[s0:s0 + B][:, src_idx, j] = cmi_from_counts(cnt)
    return out


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Boolean rejections at FDR q for the finite entries of p (any shape)."""
    flat = p.ravel()
    ok = np.isfinite(flat)
    pv = flat[ok]
    m = len(pv)
    order = np.argsort(pv)
    thresh = q * np.arange(1, m + 1) / m
    passed = pv[order] <= thresh
    k = np.max(np.flatnonzero(passed)) + 1 if passed.any() else 0
    rej = np.zeros(m, dtype=bool)
    rej[order[:k]] = True
    out = np.zeros(flat.shape, dtype=bool)
    out[ok] = rej
    return out.reshape(p.shape)


@dataclass
class WindowResult:
    te: np.ndarray           # observed TE (bits)
    te_eff: np.ndarray       # observed minus surrogate mean
    sur_mean: np.ndarray
    pval: np.ndarray
    adj: np.ndarray          # BH-filtered adjacency
    n_transitions: int


def analyse_window(w: WindowData, n_surrogates: int, fdr_q: float, rng: np.random.Generator) -> WindowResult:
    te = te_matrix(w)
    sur = surrogate_te(w, n_surrogates, rng)
    smean = sur.mean(axis=0)
    p = (1.0 + (sur >= te[None] - 1e-12).sum(axis=0)) / (n_surrogates + 1.0)
    p[np.isnan(te)] = np.nan
    return WindowResult(te, te - smean, smean, p, benjamini_hochberg(p, fdr_q), len(w.x_now))
