"""
io_pvdaq.py

PVDAQ Las Vegas (Andre Agassi Preparatory Academy) data loading.
Ported from pvdaq_lasvegas_te_validation_copy.ipynb (the more complete
of the two original PVDAQ notebooks -- the plain, non-`_copy` version
is superseded and should be treated as legacy).

Handles both single-inverter (`ac_power_hw`) and multi-inverter
(`invN_ac_power_hw`) system files, normalizes AC power by each
system's DC capacity, and applies a POA-irradiance daytime filter
(falling back to a normalized-power threshold if POA is unavailable).

Expected input layout:
    data_dir/system_id=<ID>/year=<YEAR>/*.csv
with columns including `measured_on`, `ac_power_hw` (or `invN_ac_power_hw`),
and optionally a `poa_irradiance*` column.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import PVDAQ_SYSTEM_IDS, PVDAQ_SYSTEM_NAMES, PVDAQ_POA_MIN

# DC capacity in kW, from PVDAQ's systems metadata file. Kept here as a
# single source of truth rather than re-entering it per notebook.
PVDAQ_SYSTEM_CAPACITY_KW: Dict[str, float] = {
    "34": 146.64,
    "35": 121.68,
    "1276": 68.48,
    "1277": 40.56,
    "1278": 171.36,
}


def _find_col(df: pd.DataFrame, prefix: str) -> Optional[str]:
    matches = [c for c in df.columns if c.startswith(prefix)]
    return matches[0] if matches else None


def _find_all_cols(df: pd.DataFrame, prefix: str) -> List[str]:
    return [c for c in df.columns if c.startswith(prefix)]


def _get_ac_power(df: pd.DataFrame) -> Tuple[Optional[pd.Series], Optional[str]]:
    """Single ac_power_hw column, or sum of invN_ac_power_hw columns."""
    single = _find_col(df, "ac_power_hw")
    if single:
        return df[single].copy(), single

    inv_cols = _find_all_cols(df, "inv")
    ac_inv_cols = [c for c in inv_cols if "ac_power_hw" in c]
    if ac_inv_cols:
        total = df[ac_inv_cols].clip(lower=0).sum(axis=1)
        return total, "+".join(ac_inv_cols)

    return None, None


def load_system_years(
    system_id: str, data_dir: str | Path, years: List[int], system_names: Dict[str, str]
) -> Optional[pd.DataFrame]:
    """Load all CSVs for one PVDAQ system across the given years."""
    data_dir = Path(data_dir)
    sys_path = data_dir / f"system_id={system_id}"
    if not sys_path.exists():
        print(f"  WARNING: {sys_path} not found")
        return None

    csv_files = []
    for yr in years:
        year_path = sys_path / f"year={yr}"
        if year_path.exists():
            csv_files.extend(sorted(year_path.rglob("*.csv")))
        else:
            print(f"    WARNING: Missing year folder: {year_path}")

    name = system_names.get(system_id, str(system_id))
    print(f"  System {system_id} ({name}): {len(csv_files)} CSV files")
    if not csv_files:
        print(f"  WARNING: No CSV files found for system {system_id}")
        return None

    parts = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
        except Exception as e:
            print(f"    Skip {f.name}: {e}")
            continue
        if "measured_on" not in df.columns:
            continue

        ac_series, _ = _get_ac_power(df)
        if ac_series is None:
            continue

        poa_col = _find_col(df, "poa_irradiance")
        tmp = pd.DataFrame({"measured_on": df["measured_on"].values, "ac_power": ac_series.values})
        if poa_col:
            tmp["poa_irradiance"] = df[poa_col].values

        tmp["measured_on"] = pd.to_datetime(tmp["measured_on"], errors="coerce")
        tmp = tmp.dropna(subset=["measured_on"])
        parts.append(tmp)

    if not parts:
        print(f"  WARNING: No valid data loaded for system {system_id}")
        return None

    out = (
        pd.concat(parts, ignore_index=True)
        .sort_values("measured_on")
        .drop_duplicates(subset=["measured_on"])
        .reset_index(drop=True)
    )
    print(f"    Loaded: {len(out):,} rows "
          f"({out['measured_on'].min().date()} -> {out['measured_on'].max().date()})")
    return out


def build_power_matrix(
    loaded: Dict[str, pd.DataFrame],
    system_names: Dict[str, str],
    system_capacity_kw: Dict[str, float],
    resample: str = "15min",
    poa_min: float = PVDAQ_POA_MIN,
    interpolate_limit: int = 4,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build the aligned, capacity-normalized power matrix, then filter to
    daytime rows using campus median POA irradiance (falling back to a
    normalized-power threshold only if no loaded system contributes a POA
    series). Interpolation fills the first interpolate_limit missing rows
    of each gap, including longer gaps, before residual NaNs are dropped.

    Returns (full_matrix, daytime_matrix, filter_note).
    """
    if not loaded:
        raise RuntimeError("`loaded` is empty -- no systems were successfully loaded")

    series_list, poa_series = [], []
    for sid, df in loaded.items():
        name = system_names[sid]
        s = df.set_index("measured_on")["ac_power"].clip(lower=0).resample(resample).mean()

        capacity_w = system_capacity_kw[sid] * 1000.0
        if capacity_w <= 0:
            print(f"  WARNING: Bad capacity for {name}, skipping")
            continue

        s_norm = (s / capacity_w).clip(0, 1.5)
        s_norm.name = name
        series_list.append(s_norm)

        if verbose:
            print(f"  {name}: capacity={capacity_w:.1f} W, rows={len(s):,}, "
                  f"non-zero={int((s > 0).sum()):,}")

        if "poa_irradiance" in df.columns:
            poa = df.set_index("measured_on")["poa_irradiance"].resample(resample).mean()
            poa.name = f"poa_{sid}"
            poa_series.append(poa)

    df_power = pd.concat(series_list, axis=1).interpolate(method="time", limit=interpolate_limit).dropna()

    if poa_series:
        df_poa = pd.concat(poa_series, axis=1)
        campus_poa = df_poa.median(axis=1).reindex(df_power.index).interpolate(method="time", limit=interpolate_limit)
        df_power_day = df_power.loc[campus_poa > poa_min].copy()
        filter_note = f"POA irradiance > {poa_min} W/m^2"
    else:
        df_power_day = df_power[df_power.mean(axis=1) > 0.02].copy()
        filter_note = "mean normalized power > 0.02"

    return df_power, df_power_day, filter_note


def load_pvdaq(
    data_dir: str | Path,
    years: List[int],
    system_ids: List[str] = PVDAQ_SYSTEM_IDS,
    system_names: Dict[str, str] = PVDAQ_SYSTEM_NAMES,
    system_capacity_kw: Dict[str, float] = PVDAQ_SYSTEM_CAPACITY_KW,
    resample: str = "15min",
    poa_min: float = PVDAQ_POA_MIN,
    verbose: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper: load raw system CSVs + build daytime power
    matrix in one call. Returns the daytime-filtered, capacity-normalized
    power matrix ready for TE analysis.
    """
    if verbose:
        print("=" * 60)
        print(f"  Loading PVDAQ Las Vegas systems, years={years}")
        print("=" * 60)

    raw = {sid: load_system_years(sid, data_dir, years, system_names) for sid in system_ids}
    loaded = {k: v for k, v in raw.items() if v is not None}
    if verbose:
        print(f"\nSuccessfully loaded: {len(loaded)}/{len(system_ids)} systems")

    _, df_day, filter_note = build_power_matrix(
        loaded, system_names, system_capacity_kw, resample, poa_min, verbose=verbose
    )
    if verbose:
        print(f"Daytime filter: {filter_note}")
        print(f"Daytime matrix shape: {df_day.shape}")
    return df_day
