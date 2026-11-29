"""
io_dkasc.py

DKASC Alice Springs data loading and PR extraction. Ported from the
original main.py, unchanged in logic -- only the hard-coded path is
removed in favor of a `data_dir` argument.

Expected input: Alice_Springs_2019.csv, Alice_Springs_2020.csv,
Alice_Springs_2021.csv in `data_dir`, each with a `timestamp` column
and per-system `*_Performance_Ratio` columns plus the weather-station
GHI column.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from .config import DKASC_GHI_COL, DKASC_N_SYSTEMS


def load_all_years(data_dir: str | Path) -> pd.DataFrame:
    """Load and concatenate Alice_Springs_20XX.csv files from `data_dir`."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("Alice_Springs_20*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No Alice_Springs_20XX.csv found in {data_dir}\n"
            "Place Alice_Springs_2019/2020/2021.csv in that folder."
        )
    parts = []
    for f in files:
        print(f"  Loading {f.name} ...", end=" ")
        df = pd.read_csv(f, parse_dates=["timestamp"], index_col="timestamp", low_memory=False)
        print(f"{len(df):,} rows  {df.index[0].date()} -> {df.index[-1].date()}")
        parts.append(df)

    combined = pd.concat(parts).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    print(f"  Combined: {len(combined):,} rows  "
          f"{combined.index[0].date()} -> {combined.index[-1].date()}")
    return combined


def extract_pr(
    df: pd.DataFrame,
    ghi_min: float = 100.0,
    resample: str = "15min",
    pr_clip: tuple = (0.0, 150.0),
    n_systems: int = DKASC_N_SYSTEMS,
    ghi_col: str = DKASC_GHI_COL,
    min_coverage: float = 0.70,
    interpolate_limit: int = 4,
) -> pd.DataFrame:
    """Resample -> daytime filter -> clip -> select best-coverage systems,
    Interpolation fills at most the first interpolate_limit missing rows of
    each gap, even if the gap is longer; residual NaNs are dropped. Daytime
    filtering occurs first. Includes short-name renaming (e.g. '...M1_A...' -> 'M1_A').
    """
    pr_cols = [c for c in df.columns if "Performance_Ratio" in c]
    print(f"\n  Found {len(pr_cols)} PR columns")

    df_rs = df[pr_cols + [ghi_col]].resample(resample).mean()
    daytime = df_rs[ghi_col] > ghi_min
    df_day = df_rs.loc[daytime, pr_cols].clip(*pr_clip)

    coverage = df_day.notna().mean().sort_values(ascending=False)
    good = coverage[coverage >= min_coverage].index.tolist()
    print(f"  Systems >={min_coverage:.0%} daytime coverage: {len(good)}")

    selected = good[:n_systems]
    df_sel = df_day[selected].interpolate(method="time", limit=interpolate_limit).dropna()

    rename = {}
    for c in selected:
        parts = c.split("_")
        mid_i = next((i for i, p in enumerate(parts) if p.startswith("M") and p[1:].isdigit()), None)
        if mid_i is not None and mid_i + 1 < len(parts):
            short = f"{parts[mid_i]}_{parts[mid_i+1]}"
        else:
            short = "_".join(parts[2:5])
        rename[c] = short
    df_sel.rename(columns=rename, inplace=True)

    print(f"  Selected: {list(df_sel.columns)}")
    print(f"  Shape: {df_sel.shape}  ({df_sel.index[0].date()} -> {df_sel.index[-1].date()})")
    return df_sel


def load_dkasc(
    data_dir: str | Path,
    ghi_min: float = 100.0,
    resample: str = "15min",
    pr_clip: tuple = (0.0, 150.0),
    n_systems: int = DKASC_N_SYSTEMS,
    min_coverage: float = 0.70,
    interpolate_limit: int = 4,
) -> pd.DataFrame:
    """Convenience wrapper: load raw years + extract clean PR matrix in one call."""
    raw = load_all_years(data_dir)
    return extract_pr(
        raw, ghi_min, resample, pr_clip, n_systems,
        min_coverage=min_coverage, interpolate_limit=interpolate_limit,
    )
