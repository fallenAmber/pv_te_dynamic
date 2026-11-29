"""Phase 1: build data/analysis_master.parquet from the raw DKASC yearly files.

Steps, all parameters from config/config.toml:
  1. read the 12 fixed nodes' active power, GHI, tilted irradiance (GTI) and air temperature;
  2. average to 15 minutes; keep daytime bins (GHI > ghi_min);
  3. set implausible power to missing; fill missing runs of <= interp_max_gap_rows rows
     that are bounded inside one day (power, temperature, GTI);
  4. recompute PR = P / (capacity * GTI/1000), missing where GTI is out (DKASC's own PR is
     invalid during tilted-pyranometer outages, so it is not used);
  5. drop rows still missing any node power, GHI or temperature;
  6. flag valid_transition: row n has a retained successor exactly one step later on the same day;
  7. add the pvlib clear-sky GHI and clear-sky index kt;
  8. add split (dev/test) and exclusion flags.

Run:  .venv/bin/python -m preprocessing.build_master
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path = ROOT / "config" / "config.toml") -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def power_column(node: dict) -> str:
    """Raw active-power column (kW) for one node. DKASC's own PR column is not used:
    it divides by the tilted pyranometer and is invalid whenever that sensor is out."""
    stem = f"{node['source_id']}_DKA_{node['node']}_Phase" + ("_II" if node["source_id"] == 218 else "")
    return stem + "_Active_Power"


def read_raw(cfg: dict) -> pd.DataFrame:
    site, nodes = cfg["site"], cfg["nodes"]
    rename = {site["ghi_col"]: "ghi", site["gti_col"]: "gti", site["dhi_col"]: "dhi", site["temp_col"]: "temp"}
    for n in nodes:
        rename[power_column(n)] = f"p_{n['node']}"
    parts = []
    for y in cfg["data"]["years"]:
        f = ROOT / cfg["data"]["raw_dir"] / cfg["data"]["file_pattern"].format(year=y)
        df = pd.read_csv(f, usecols=["timestamp", *rename], parse_dates=["timestamp"], index_col="timestamp")
        parts.append(df[df.index.year == y])  # each file also holds the first day of the next year
    df = pd.concat(parts).sort_index().rename(columns=rename)
    if df.index.duplicated().any():
        raise ValueError("duplicate timestamps after concatenation")
    return df


def fill_short_gaps(s: pd.Series, max_rows: int) -> pd.Series:
    """Linearly (in time) fill missing runs of <= max_rows that have valid values on both sides
    within the same calendar day. Longer runs and runs touching a day edge stay missing."""
    out = s.copy()
    for _, day in s.groupby(s.index.date):
        isna = day.isna()
        if not isna.any():
            continue
        run_id = (isna != isna.shift()).cumsum()
        filled = day.interpolate(method="time", limit_area="inside")
        for _, run in day[isna].groupby(run_id[isna]):
            if len(run) <= max_rows:
                out.loc[run.index] = filled.loc[run.index]
    return out


def valid_transitions(index: pd.DatetimeIndex, step: pd.Timedelta) -> np.ndarray:
    """True at row n when row n+1 is exactly `step` later and on the same calendar day."""
    t = index.to_numpy()
    ok = np.zeros(len(t), dtype=bool)
    if len(t) > 1:
        same_day = index.normalize()[1:] == index.normalize()[:-1]
        ok[:-1] = ((t[1:] - t[:-1]) == step.to_timedelta64()) & same_day
    return ok


def clear_sky(index: pd.DatetimeIndex, cfg: dict) -> pd.Series:
    s, p = cfg["site"], cfg["preprocessing"]
    loc = pvlib.location.Location(s["latitude"], s["longitude"], tz=s["timezone"], altitude=s["altitude_m"])
    t = (index + pd.Timedelta(minutes=p["clearsky_offset_min"])).tz_localize(s["timezone"])
    cs = loc.get_clearsky(t, model=p["clearsky_model"])["ghi"]
    return pd.Series(cs.to_numpy(), index=index, name="ghi_clearsky")


def build(cfg: dict) -> tuple[pd.DataFrame, dict]:
    p = cfg["preprocessing"]
    node_names = [n["node"] for n in cfg["nodes"]]
    pr_cols = [f"pr_{n}" for n in node_names]
    p_cols = [f"p_{n}" for n in node_names]
    step = pd.Timedelta(p["resample"])
    stats: dict = {}

    raw = read_raw(cfg)
    rs = raw.resample(p["resample"]).mean()

    # meteorological coverage: share of astronomically daytime bins (clear-sky GHI > ghi_min) with a value
    cs_all = clear_sky(rs.index, cfg)
    astro_day = cs_all > p["ghi_min"]
    stats["met_coverage"] = {
        col: rs.loc[astro_day, col].notna().groupby(rs.index[astro_day].year).mean().round(4).to_dict()
        for col in ["ghi", "temp"]
    }

    day = rs[rs["ghi"] > p["ghi_min"]].copy()
    stats["daytime_bins"] = day.groupby(day.index.year).size().to_dict()

    cap = pd.Series({f"p_{n['node']}": n["capacity_kw"] for n in cfg["nodes"]})
    frac = day[p_cols] / cap
    bad_p = (frac < p["p_valid_min_frac"]) | (frac > p["p_valid_max_frac"])
    stats["power_out_of_range"] = {c: int(bad_p[c].sum()) for c in p_cols}
    day[p_cols] = day[p_cols].mask(bad_p)

    fill_cols = p_cols + ["temp", "gti", "dhi"]
    missing_before = day[fill_cols].isna()
    for c in fill_cols:
        day[c] = fill_short_gaps(day[c], p["interp_max_gap_rows"])
    filled = missing_before & day[fill_cols].notna()
    stats["missing_before_fill"] = {c: int(missing_before[c].sum()) for c in fill_cols}
    stats["filled"] = {c: int(filled[c].sum()) for c in fill_cols}

    # Recomputed PR (percent); missing where the tilted pyranometer is out or implausible.
    gti_ok = day["gti"] >= p["gti_min"]
    for n in node_names:
        pr = day[f"p_{n}"] / (cap[f"p_{n}"] * day["gti"] / 1000.0) * 100.0
        day[f"pr_{n}"] = pr.where(gti_ok & pr.between(p["pr_valid_min"], p["pr_valid_max"]))
    stats["pr_missing"] = {c: int(day[c].isna().sum()) for c in pr_cols}

    day["dfrac"] = (day["dhi"] / day["ghi"]).clip(0, 1.2)   # diffuse fraction
    required = p_cols + ["ghi", "temp"]
    keep = day[required].notna().all(axis=1)
    stats["dropped_rows"] = day[~keep].groupby(day.index[~keep].year).size().to_dict()
    m = day[keep].copy()
    m["interpolated"] = filled.loc[keep, p_cols + ["temp"]].any(axis=1)
    m["gti_available"] = gti_ok.loc[keep]
    m["pr_complete"] = m[pr_cols].notna().all(axis=1)

    m["valid_transition"] = valid_transitions(m.index, step)
    m["ghi_clearsky"] = cs_all.loc[m.index]
    kt = m["ghi"] / m["ghi_clearsky"]
    m["kt"] = kt.where((m["ghi_clearsky"] > 0) & (kt <= p["kt_max"]))
    stats["kt_missing"] = int(m["kt"].isna().sum())

    dev, test = set(cfg["data"]["dev_years"]), set(cfg["data"]["test_years"])
    m["split"] = np.where(m.index.year.isin(list(dev)), "dev", np.where(m.index.year.isin(list(test)), "test", "none"))
    m["excluded"] = False
    for ex in cfg.get("exclusions", []):
        m.loc[ex["start"]:ex["end"], "excluded"] = True

    col_order = ["split", "ghi", "ghi_clearsky", "kt", "dhi", "dfrac", "gti", "temp", *p_cols, *pr_cols,
                 "valid_transition", "interpolated", "gti_available", "pr_complete", "excluded"]
    m = m[col_order]
    m.index.name = "timestamp"
    return m, stats


def coverage_table(m: pd.DataFrame, stats: dict) -> pd.DataFrame:
    g = m.groupby(m.index.year)
    tab = pd.DataFrame({
        "split": g["split"].first(),
        "daytime_bins": pd.Series(stats["daytime_bins"]),
        "retained_rows": g.size(),
        "valid_transitions": g["valid_transition"].sum(),
        "interpolated_rows": g["interpolated"].sum(),
        "excluded_rows": g["excluded"].sum(),
        "pr_complete_rows": g["pr_complete"].sum(),
        "days_with_data": g.apply(lambda d: d.index.normalize().nunique()),
        "median_rows_per_day": g.apply(lambda d: d.groupby(d.index.date).size().median()),
        "ghi_coverage": pd.Series(stats["met_coverage"]["ghi"]),
        "temp_coverage": pd.Series(stats["met_coverage"]["temp"]),
    })
    tab.index.name = "year"
    tab["retained_share"] = (tab["retained_rows"] / tab["daytime_bins"]).round(4)
    return tab


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg = load_config()
    m, stats = build(cfg)
    out = ROOT / cfg["data"]["master_path"]
    m.to_parquet(out)
    res = ROOT / "results" / "phase1"
    res.mkdir(parents=True, exist_ok=True)
    tab = coverage_table(m, stats)
    tab.to_csv(res / "coverage_by_year.csv")

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    meta = {
        "git_commit": commit or "uncommitted",
        "config_sha256": sha256(ROOT / "config" / "config.toml"),
        "inputs": {f.name: sha256(f) for f in sorted((ROOT / cfg["data"]["raw_dir"]).glob("Alice_Springs_*.csv"))},
        "output_sha256": sha256(out),
        "rows": len(m),
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "pvlib": pvlib.__version__},
        "stats": stats,
    }
    (res / "build_master_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print(tab.to_string())
    print(f"\nwrote {out.relative_to(ROOT)}  rows={len(m):,}")


if __name__ == "__main__":
    main()
