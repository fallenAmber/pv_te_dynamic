"""Node-level and global metrics for a sequence of directed adjacency/weight matrices.

Conventions (stated here and in the report):
- A[t, i, j] = 1 if edge i -> j is significant in window t (BH); diagonal ignored.
- Strength uses effective weights on significant edges only: s_out(i) = sum_j A_ij * max(w_eff_ij, 0).
- Incident-edge turnover of node i between windows a and b = number of its in- and out-edges
  that appear or disappear.
- Triangles and degree-degree correlation use the UNDIRECTED projection A_u = A or A^T.
"""
from __future__ import annotations

import numpy as np


def clean(A: np.ndarray) -> np.ndarray:
    A = A.astype(bool).copy()
    idx = np.arange(A.shape[-1])
    A[..., idx, idx] = False
    return A


def node_metrics(A: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """A, W: (T, N, N). Returns arrays (T, N)."""
    A = clean(A)
    Wp = np.where(A, np.clip(np.nan_to_num(W), 0, None), 0.0)
    return {"in_degree": A.sum(1).astype(float), "out_degree": A.sum(2).astype(float),
            "in_strength": Wp.sum(1), "out_strength": Wp.sum(2)}


def incident_turnover(A: np.ndarray, lag: int) -> np.ndarray:
    """(T, N) count of node i's incident edges that changed between t-lag and t (NaN for t < lag)."""
    A = clean(A)
    out = np.full(A.shape[:2], np.nan)
    flip = A[lag:] ^ A[:-lag]
    out[lag:] = flip.sum(2) + flip.sum(1)
    return out


def undirected(A: np.ndarray) -> np.ndarray:
    A = clean(A)
    return A | np.swapaxes(A, -1, -2)


def triangles(A: np.ndarray) -> float:
    U = undirected(A).astype(float)
    return float(np.trace(U @ U @ U) / 6.0)


def degree_correlation(A: np.ndarray) -> float:
    """Pearson correlation of degrees at the two ends of each undirected edge (both orientations)."""
    U = undirected(A)
    k = U.sum(1)
    i, j = np.nonzero(U)
    if len(i) < 3 or np.std(k[i]) == 0:
        return np.nan
    return float(np.corrcoef(k[i], k[j])[0, 1])


def global_series(A: np.ndarray, lag: int) -> dict[str, np.ndarray]:
    A = clean(A)
    T = len(A)
    edges = A.sum((1, 2)).astype(float)
    turnover = np.full(T, np.nan)
    for t in range(lag, T):
        union = (A[t] | A[t - lag]).sum()
        turnover[t] = (A[t] ^ A[t - lag]).sum() / union if union else 0.0
    return {"edges": edges, "turnover": turnover,
            "triangles": np.array([triangles(a) for a in A]),
            "degree_corr": np.array([degree_correlation(a) for a in A])}


def degree_preserving_samples(A: np.ndarray, n_samples: int, rng: np.random.Generator,
                              swaps_per_edge: int = 10) -> list[np.ndarray]:
    """Directed edge swaps (a->b, c->d) -> (a->d, c->b) that keep every in- and out-degree,
    with no self-loops or multi-edges."""
    A = clean(A)
    out = []
    for _ in range(n_samples):
        B = A.copy()
        src, dst = np.nonzero(B)
        E = len(src)
        if E < 2:
            out.append(B)
            continue
        for _ in range(swaps_per_edge * E):
            e1, e2 = rng.integers(E, size=2)
            a, b, c, d = src[e1], dst[e1], src[e2], dst[e2]
            if a == d or c == b or B[a, d] or B[c, b] or e1 == e2:
                continue
            B[a, b] = B[c, d] = False
            B[a, d] = B[c, b] = True
            dst[e1], dst[e2] = d, b
        out.append(B)
    return out
