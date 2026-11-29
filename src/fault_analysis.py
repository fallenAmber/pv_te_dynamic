"""DKASC fault-adjacent analysis.

Final results use the union of fault windows, with fault labels taking
precedence over all buffers. Normal and fault subsets retain their timestamp
indices; elapsed-time TE excludes transitions across gaps in either subset.

The old pre/post helper is retained for historical comparisons only. Setting
lag_mode='observation' on the final analysis isolates the labeling correction;
those diagnostic outputs must not be reported as final elapsed-time results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, ks_2samp

from .transfer_entropy import transfer_entropy, transition_summary


# ── 1. LEGACY (pre/post, first-8-systems) -- do not use for journal numbers ──

def legacy_pre_post_fault_analysis(
    df: pd.DataFrame,
    fault_events: List[Tuple[str, str]],
    pre_days: int = 14,
    post_days: int = 7,
    lag: int = 1,
    n_bins: int = 6,
    n_systems_subset: int = 8,
) -> pd.DataFrame:
    """Reproduction of the original main.py fault_analysis(). Kept for
    historical/legacy comparison only -- NOT the journal-authoritative
    fault analysis. Restricted to `systems[:n_systems_subset]`.
    """
    systems = df.columns.tolist()[:n_systems_subset]
    pairs = [(s, t) for s in systems for t in systems if s != t]
    records = []

    for date_str, desc in fault_events:
        event = pd.Timestamp(date_str)
        for period, start, end in [
            ("pre", event - pd.Timedelta(days=pre_days), event),
            ("post", event, event + pd.Timedelta(days=post_days)),
        ]:
            chunk = df.loc[start:end]
            if len(chunk) < 20:
                continue
            te_vals = [
                transfer_entropy(chunk[s].values, chunk[t].values, lag, n_bins,
                                 lag_mode="observation")
                for s, t in pairs if s in chunk and t in chunk
            ]
            records.append({
                "date": date_str,
                "event": desc,
                "period": period,
                "mean_TE": np.mean(te_vals) if te_vals else np.nan,
                "mean_PR": chunk.mean().mean(),
            })

    return pd.DataFrame(records)


# ── 2. JOURNAL-AUTHORITATIVE (normal vs fault-adjacent distribution) ────────

def label_periods(
    df: pd.DataFrame,
    fault_events: List[Tuple[str, str]],
    pre_days: int = 7,
    post_days: int = 7,
    buffer_days: int = 7,
) -> pd.Series:
    """Label every timestep as 'fault', 'buffer', or 'normal' relative
    to the full documented event list.

    fault : within [event - pre_days, event + post_days]
    buffer: just outside the fault window (excluded from 'normal')
    normal: everything else
    """
    if min(pre_days, post_days, buffer_days) < 0:
        raise ValueError("Window widths must be nonnegative")
    fault_union = np.zeros(len(df), dtype=bool)
    outer_union = np.zeros(len(df), dtype=bool)
    for date_str, _ in fault_events:
        event = pd.Timestamp(date_str)
        f_start = event - pd.Timedelta(days=pre_days)
        f_end = event + pd.Timedelta(days=post_days)
        buf_start = f_start - pd.Timedelta(days=buffer_days)
        buf_end = f_end + pd.Timedelta(days=buffer_days)

        outer_union |= (df.index >= buf_start) & (df.index <= buf_end)
        fault_union |= (df.index >= f_start) & (df.index <= f_end)
    # Apply priorities once, after collecting every event. Fault windows
    # always win over buffers, irrespective of event order.
    label = pd.Series("normal", index=df.index)
    label.loc[outer_union] = "buffer"
    label.loc[fault_union] = "fault"
    return label


@dataclass
class FaultAdjacentResult:
    te_normal: np.ndarray
    te_fault: np.ndarray
    mean_normal: float
    mean_fault: float
    delta_mean: float
    t_stat: float
    t_pval: float
    ks_stat: float
    ks_pval: float
    label_counts: dict
    transition_counts: dict


def final_fault_adjacent_distribution_analysis(
    df: pd.DataFrame,
    fault_events: List[Tuple[str, str]],
    pre_days: int = 7,
    post_days: int = 7,
    buffer_days: int = 7,
    lag: int = 1,
    n_bins: int = 6,
    min_rows: int = 50,
    *,
    interval: str = "15min",
    lag_mode: str = "elapsed",
) -> FaultAdjacentResult:
    """The journal-authoritative fault-adjacent TE analysis. Computes
    pairwise TE across ALL directed pairs, separately for the 'normal'
    and 'fault' periods, and tests the distributional difference.
    This is the function whose output should be cited in the manuscript.
    """
    label = label_periods(df, fault_events, pre_days, post_days, buffer_days)
    counts = label.value_counts().to_dict()

    systems = df.columns.tolist()
    all_pairs = [(s, t) for s in systems for t in systems if s != t]
    normal_df = df[label == "normal"]
    fault_df = df[label == "fault"]

    transition_counts = {
        name: transition_summary(subset.index, lag, interval, lag_mode)
        for name, subset in [("normal", normal_df), ("fault", fault_df)]
    }
    if any(v["valid_transitions"] < min_rows for v in transition_counts.values()):
        raise ValueError(f"Fewer than {min_rows} valid transitions in a class: {transition_counts}")

    te_normal, te_fault = [], []
    for src, tgt in all_pairs:
        if len(normal_df) > min_rows:
            te_normal.append(
                transfer_entropy(normal_df[src].values, normal_df[tgt].values, lag, n_bins,
                                 timestamps=normal_df.index, interval=interval, lag_mode=lag_mode)
            )
        if len(fault_df) > min_rows:
            te_fault.append(
                transfer_entropy(fault_df[src].values, fault_df[tgt].values, lag, n_bins,
                                 timestamps=fault_df.index, interval=interval, lag_mode=lag_mode)
            )

    te_normal = np.array(te_normal)
    te_fault = np.array(te_fault)

    if len(te_normal) == 0 or len(te_fault) == 0:
        raise ValueError(
            "Not enough normal or fault-adjacent data to compare TE distributions "
            f"(normal={len(te_normal)}, fault={len(te_fault)}). Check fault_events, "
            "pre_days/post_days/buffer_days, and min_rows against the data span."
        )

    # equal_var=False -> Welch's t-test (does not assume equal variance
    # between normal and fault-adjacent TE distributions). The docstring
    # above promises Welch's test, so the call must match.
    t_stat, t_pval = ttest_ind(te_fault, te_normal, equal_var=False)
    ks_stat, ks_pval = ks_2samp(te_fault, te_normal)

    return FaultAdjacentResult(
        te_normal=te_normal,
        te_fault=te_fault,
        mean_normal=float(te_normal.mean()),
        mean_fault=float(te_fault.mean()),
        delta_mean=float(te_fault.mean() - te_normal.mean()),
        t_stat=float(t_stat),
        t_pval=float(t_pval),
        ks_stat=float(ks_stat),
        ks_pval=float(ks_pval),
        label_counts=counts,
        transition_counts=transition_counts,
    )
