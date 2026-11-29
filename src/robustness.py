"""
robustness.py

Shared robustness checks, usable on either DKASC or PVDAQ data:

  - bin_sensitivity(): re-run the TE matrix at several n_bins values
  - lag_sensitivity(): re-run the TE matrix at several lag values
  - year_by_year(): re-run the TE matrix separately per calendar year

These were previously implemented only inside the PVDAQ `_copy`
notebook. They are generalized here so DKASC gets the same robustness
treatment (see plan: reviewers will expect symmetry between sites).

Each function accepts an optional `out_dir`. When given, it writes the
FULL per-system network-metrics table (out/in/net/role for every
system, not just top-1) to a separate CSV per configuration, e.g.
`robustness_network_metrics_bin_4.csv`. This matters because the
summary row returned by each function only reports top_source /
top_sink -- that is evidence for "the #1-ranked system changed",
not for "the group of systems acting as sources/sinks changed".
Do not claim group-level stability in the manuscript from the summary
table alone; check the per-configuration full-metrics CSVs.

Known issues to watch when interpreting output (confirmed present in
the DKASC/PVDAQ --final --robustness run):
  - TE spread (max/min) is highly sensitive to n_bins. Report the full
    sensitivity table, not a single headline spread value.
  - Top-ranked source/sink can shift across bin/lag settings even when
    the underlying systems are closely ranked in the main analysis
    (e.g. DKASC M1_A net +0.332 vs M7_A net +0.290). Report this as
    "the top rank is sensitive to parameter choice among a small set
    of closely-ranked systems", not as evidence of a temporal/physical
    mechanism -- the full net-flow table is needed to say anything
    about the underlying group of sources/sinks staying stable.
  - Per-year orthogonality (|Pearson r| vs |TE asymmetry|) can differ
    sharply by year; a single pooled multi-year r/p can mask a
    significant single-year relationship (confirmed: PVDAQ 2018
    r=0.706, p=0.022 vs pooled r=-0.096, p=0.792). Report per-year
    alongside pooled, and note the pair-count -- see next point.
  - With few systems (e.g. PVDAQ's 5 -> C(5,2)=10 undirected pairs),
    a per-year orthogonality r/p is estimated from a small sample and
    is fragile to one or two pairs. Report it as a sensitivity finding,
    not as evidence against the pooled result.
  - A year with a small or partial-coverage sample (few daytime rows)
    will have noisier significance and orthogonality estimates -- flag
    sample size next to any such result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .transfer_entropy import build_te_matrix, transition_summary
from .network_metrics import network_metrics

# Below this pair count, an orthogonality r/p estimate is flagged as
# low-power in printed output (PVDAQ's 5 systems -> 10 pairs triggers this).
MIN_PAIRS_FOR_STABLE_ORTHOGONALITY = 15


def _summarize_run(
    te_val: pd.DataFrame,
    te_sig: pd.DataFrame,
    corr_mat: pd.DataFrame | None = None,
    out_dir: Optional[Path] = None,
    metrics_filename: Optional[str] = None,
    te_pval: pd.DataFrame | None = None,
) -> Dict[str, float]:
    systems = te_val.columns.tolist()
    off_diag = te_val.values[~np.eye(len(systems), dtype=bool)]
    n_pairs = len(off_diag)
    n_sig = int(te_sig.values.sum())

    metrics = network_metrics(te_val, te_sig)
    top_source = metrics.index[0]
    top_sink = metrics.index[-1]

    # Persist the FULL per-system table, not just top-1, so group-level
    # stability claims ("the same systems stayed sources/sinks") can
    # actually be checked rather than assumed from the summary row.
    if out_dir is not None and metrics_filename is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / metrics_filename
        metrics.to_csv(path)
        te_val.to_csv(out_dir / metrics_filename.replace("network_metrics", "TE_matrix"))
        te_sig.to_csv(out_dir / metrics_filename.replace("network_metrics", "TE_significant"))
        if te_pval is not None:
            te_pval.to_csv(out_dir / metrics_filename.replace("network_metrics", "TE_pvalues"))
        print(f"    saved full network metrics -> {path}")

    out = {
        "n_systems": len(systems),
        "directed_pairs": n_pairs,
        "significant_pairs": n_sig,
        "significant_pct": 100 * n_sig / n_pairs if n_pairs else float("nan"),
        "te_min": float(off_diag.min()),
        "te_max": float(off_diag.max()),
        "te_spread": float(off_diag.max() / off_diag.min()) if off_diag.min() > 0 else float("nan"),
        "mean_te": float(off_diag.mean()),
        "top_source": top_source,
        "top_source_net": float(metrics.loc[top_source, "net"]),
        "top_sink": top_sink,
        "top_sink_net": float(metrics.loc[top_sink, "net"]),
    }

    if corr_mat is not None:
        from itertools import combinations
        pairs = list(combinations(systems, 2))
        abs_corr = np.array([abs(corr_mat.loc[s, t]) for s, t in pairs])
        abs_asym = np.array([abs(te_val.loc[s, t] - te_val.loc[t, s]) for s, t in pairs])
        r, p = pearsonr(abs_corr, abs_asym)
        out["r_corr_vs_asym"] = float(r)
        out["p_corr_vs_asym"] = float(p)
        out["mean_abs_asym"] = float(abs_asym.mean())
        out["n_pairs_orthogonality"] = len(pairs)
        if len(pairs) < MIN_PAIRS_FOR_STABLE_ORTHOGONALITY:
            print(f"    NOTE: orthogonality r/p estimated from only {len(pairs)} pairs "
                  f"-- low power, report as a sensitivity finding, not conclusive evidence.")

    return out


def bin_sensitivity(
    df: pd.DataFrame,
    bin_values: Sequence[int] = (4, 6, 8),
    lag: int = 1,
    n_shuffle: int = 100,
    seed: int = 42,
    verbose: bool = True,
    out_dir: Optional[Path] = None,
    interval: str = "15min",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Re-run the TE matrix at each bin count. Returns one summary row
    per bin count. TE spread is expected to move substantially with
    bin count -- report the full table, not just one value.

    If `out_dir` is given, also writes
    `robustness_network_metrics_bin_<n>.csv` (full per-system out/in/
    net/role table) for each bin count, so group-level source/sink
    stability can be checked directly rather than inferred from top-1.
    """
    rows = []
    for n_bins in bin_values:
        if verbose:
            print(f"\n--- BIN SENSITIVITY: n_bins = {n_bins} ---")
        te_val, te_sig, te_pval, _ = build_te_matrix(
            df, lag=lag, n_bins=n_bins, n_shuffle=n_shuffle, seed=seed, verbose=verbose,
            interval=interval, alpha=alpha
        )
        fname = f"robustness_network_metrics_bin_{n_bins}.csv" if out_dir is not None else None
        summary = _summarize_run(te_val, te_sig, out_dir=out_dir, metrics_filename=fname, te_pval=te_pval)
        summary.update(transition_summary(df.index, lag, interval))
        summary["n_bins"] = n_bins
        rows.append(summary)
    return pd.DataFrame(rows).set_index("n_bins")


def lag_sensitivity(
    df: pd.DataFrame,
    lag_values: Sequence[int] = (1, 2, 3),
    n_bins: int = 6,
    n_shuffle: int = 100,
    resample_minutes: int = 15,
    seed: int = 42,
    verbose: bool = True,
    out_dir: Optional[Path] = None,
    interval: str = "15min",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Re-run the TE matrix at each lag (in resampling steps). Records
    both the step count and the corresponding wall-clock minutes.

    If `out_dir` is given, also writes
    `robustness_network_metrics_lag_<steps>.csv` (full per-system
    table) for each lag.
    """
    rows = []
    for lag in lag_values:
        if verbose:
            print(f"\n--- LAG SENSITIVITY: lag = {lag} step(s) ---")
        te_val, te_sig, te_pval, _ = build_te_matrix(
            df, lag=lag, n_bins=n_bins, n_shuffle=n_shuffle, seed=seed, verbose=verbose,
            interval=interval, alpha=alpha
        )
        fname = f"robustness_network_metrics_lag_{lag}.csv" if out_dir is not None else None
        summary = _summarize_run(te_val, te_sig, out_dir=out_dir, metrics_filename=fname, te_pval=te_pval)
        summary.update(transition_summary(df.index, lag, interval))
        summary["lag_steps"] = lag
        summary["lag_minutes"] = lag * pd.Timedelta(interval).total_seconds() / 60
        rows.append(summary)
    return pd.DataFrame(rows).set_index("lag_steps")


def year_by_year(
    df_by_year: Dict[int, pd.DataFrame],
    corr_by_year: Dict[int, pd.DataFrame] | None = None,
    lag: int = 1,
    n_bins: int = 6,
    n_shuffle: int = 100,
    seed: int = 42,
    verbose: bool = True,
    out_dir: Optional[Path] = None,
    interval: str = "15min",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Re-run the TE matrix separately for each year's data.

    `df_by_year` maps year -> PR DataFrame for that year only.
    `corr_by_year`, if provided, maps year -> Pearson correlation matrix
    for that year, enabling a per-year orthogonality check alongside
    the pooled multi-year check. Flag any year whose r/p diverges from
    the pooled result -- confirmed for PVDAQ 2018 (r=0.706, p=0.022)
    despite a non-significant pooled result -- and note the pair count
    behind that estimate (see MIN_PAIRS_FOR_STABLE_ORTHOGONALITY).

    If `out_dir` is given, also writes
    `robustness_network_metrics_year_<year>.csv` (full per-system
    table) for each year.
    """
    rows = []
    for year, df_year in sorted(df_by_year.items()):
        if verbose:
            print(f"\n--- YEAR-BY-YEAR ROBUSTNESS: {year} ({len(df_year):,} daytime rows) ---")
        te_val, te_sig, te_pval, _ = build_te_matrix(
            df_year, lag=lag, n_bins=n_bins, n_shuffle=n_shuffle, seed=seed, verbose=verbose,
            interval=interval, alpha=alpha
        )
        corr_mat = None
        if corr_by_year is not None and year in corr_by_year:
            corr_mat = corr_by_year[year]
        fname = f"robustness_network_metrics_year_{year}.csv" if out_dir is not None else None
        summary = _summarize_run(te_val, te_sig, corr_mat, out_dir=out_dir, metrics_filename=fname, te_pval=te_pval)
        summary.update(transition_summary(df_year.index, lag, interval))
        summary["year"] = year
        summary["daytime_rows"] = len(df_year)
        rows.append(summary)
    return pd.DataFrame(rows).set_index("year")
