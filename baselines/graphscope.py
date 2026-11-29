"""Compact re-implementation of GraphScope (Sun, Faloutsos, Papadimitriou, Yu, KDD 2007).

Parameter-free segmentation of a stream of directed binary graphs by minimum description length.
A segment is a run of consecutive graphs sharing one source partition (k groups) and one
destination partition (l groups). Encoding cost of a segment:
    log*(n_graphs) + log*(k) + log*(l) + m*H(P) + n*H(Q)
    + sum_{p,q} [ log*(E_pq + 1) + n_graphs * m_p * n_q * H_b(density_pq) ]
where H(P) is the entropy of the group-size distribution and H_b the binary entropy of each
block's edge density across all graphs in the segment (bits).
Online: for each new graph, compare the cost of appending it to the current segment with the cost
of closing the segment and starting a new one; a new segment start is a change point.
Partition search: for each (k, l) up to max_groups, alternate greedy reassignment of sources and
destinations from a degree-ordered start; keep the cheapest.
"""
from __future__ import annotations

import numpy as np


def log_star(x: float) -> float:
    x = float(x)
    c = np.log2(2.865064)
    while x > 1:
        x = np.log2(x)
        c += x
    return c


def _hb(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _block_cost(S: np.ndarray, T: int, rows: np.ndarray, cols: np.ndarray, k: int, l: int) -> float:
    """S = sum of the segment's adjacency matrices, T = number of graphs (block costs depend only on these)."""
    R = np.eye(k)[rows]           # m x k
    C = np.eye(l)[cols]           # n x l
    E = R.T @ S @ C
    size = np.outer(R.sum(0), C.sum(0)) * T
    with np.errstate(invalid="ignore", divide="ignore"):
        dens = np.where(size > 0, E / size, 0)
    cost = np.where(size > 0, size * _hb(dens), 0).sum()
    cost += sum(log_star(e + 1) for e in E.ravel())
    return float(cost)


def _partition_cost(labels: np.ndarray, k: int) -> float:
    counts = np.bincount(labels, minlength=k)
    p = counts[counts > 0] / len(labels)
    return float(len(labels) * -(p * np.log2(p)).sum())


def segment_cost(G: np.ndarray, max_groups: int = 4, n_iter: int = 6) -> float:
    return segment_cost_from_sum(G.sum(0), len(G), max_groups, n_iter)


def segment_cost_from_sum(S: np.ndarray, T: int, max_groups: int = 4, n_iter: int = 6) -> float:
    m, n = S.shape
    best = np.inf
    out_deg, in_deg = S.sum(1), S.sum(0)
    for k in range(1, max_groups + 1):
        for l in range(1, max_groups + 1):
            rows = np.minimum((np.argsort(np.argsort(out_deg)) * k) // m, k - 1)
            cols = np.minimum((np.argsort(np.argsort(in_deg)) * l) // n, l - 1)
            cur = _block_cost(S, T, rows, cols, k, l)
            for _ in range(n_iter):
                changed = False
                for i in range(m):
                    for g in range(k):
                        if g == rows[i]:
                            continue
                        old = rows[i]
                        rows[i] = g
                        c = _block_cost(S, T, rows, cols, k, l)
                        if c < cur - 1e-9:
                            cur, changed = c, True
                        else:
                            rows[i] = old
                for j in range(n):
                    for g in range(l):
                        if g == cols[j]:
                            continue
                        old = cols[j]
                        cols[j] = g
                        c = _block_cost(S, T, rows, cols, k, l)
                        if c < cur - 1e-9:
                            cur, changed = c, True
                        else:
                            cols[j] = old
                if not changed:
                    break
            total = (log_star(T) + log_star(k) + log_star(l) + _partition_cost(rows, k)
                     + _partition_cost(cols, l) + cur)
            best = min(best, total)
    return best


def graphscope(A: np.ndarray, max_groups: int = 4) -> list[int]:
    """Return indices t where a new segment starts (first graph always starts one; it is excluded)."""
    A = A.astype(float).copy()
    idx = np.arange(A.shape[1])
    A[:, idx, idx] = 0
    starts, seg_start = [], 0
    csum = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    cur_cost = segment_cost_from_sum(A[0], 1, max_groups)
    for t in range(1, len(A)):
        merged = segment_cost_from_sum(csum[t + 1] - csum[seg_start], t + 1 - seg_start, max_groups)
        new = segment_cost_from_sum(A[t], 1, max_groups)
        if cur_cost + new < merged:
            starts.append(t)
            seg_start, cur_cost = t, new
        else:
            cur_cost = merged
    return starts
