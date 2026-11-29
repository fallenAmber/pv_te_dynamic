"""Phase 7 PVDAQ replication (structural only, no event evaluation).

Site: NREL PVDAQ, Andre Agassi Preparatory Academy, Las Vegas; 5 systems, 2018-2020 (prior loader
src/io_pvdaq.py, capacity-normalized AC power, daytime = campus median POA > threshold).
Node signal: normalized power / campus POA (the analogue of power / GHI at DKASC).
Conditioning: empirical clear-sky index z = campus POA / 95th percentile of campus POA at the same
15-minute slot within +-15 days. No diffuse sensor exists here, so the DKASC set (kt, diffuse
fraction) cannot be reproduced; this is stated in the report.
Same estimator: 28-day windows, 7-day step, 3 bins, lag 1, day-block derangement surrogates,
BH q = 0.05 across 20 pairs. S = 999 (min p = 0.001 < 0.05/20).
Checks repeated from Phase 4: (1) does conditional-TE density depend on the weather regime / season,
(2) do triangles and degree correlation follow the degree-preserving null, (3) is strength change
explained by degree change.

Run:  .venv/bin/python -m extensions.pvdaq_replication [--workers 2]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from networks.metrics import degree_correlation, degree_preserving_samples, node_metrics, triangles
from preprocessing.build_master import ROOT, valid_transitions
from src.config import PVDAQ_POA_MIN, PVDAQ_SYSTEM_IDS, PVDAQ_SYSTEM_NAMES
from src.io_pvdaq import PVDAQ_SYSTEM_CAPACITY_KW as SYSTEM_CAPACITY_KW, build_power_matrix, load_system_years
from te.estimator import analyse_window, build_window

YEARS = [2018, 2019, 2020]
WINDOW, STEP, BINS, S, Q = 28, 7, 3, 999, 0.05


def load() -> tuple[pd.DataFrame, list[str]]:
    data = ROOT / "data" / "raw" / "pvdaq"
    loaded = {}
    for sid in PVDAQ_SYSTEM_IDS:
        d = load_system_years(sid, data, YEARS, PVDAQ_SYSTEM_NAMES)
        if d is not None:
            loaded[sid] = d
    full, day, note = build_power_matrix(loaded, PVDAQ_SYSTEM_NAMES, SYSTEM_CAPACITY_KW, verbose=False)
    poa = pd.concat([d.set_index("measured_on")["poa_irradiance"].resample("15min").mean()
                     for d in loaded.values() if "poa_irradiance" in d.columns], axis=1).median(axis=1)
    poa = poa.reindex(day.index)
    names = list(day.columns)
    df = day.div(poa, axis=0)
    df = df[np.isfinite(df).all(1) & (poa > PVDAQ_POA_MIN)]
    poa = poa.loc[df.index]
    slot = df.index.hour * 4 + df.index.minute // 15
    doy = df.index.dayofyear
    ref = pd.Series(np.nan, index=df.index)
    tmp = pd.DataFrame({"poa": poa, "slot": slot, "doy": doy})
    for s_ in np.unique(slot):
        sub = tmp[tmp.slot == s_]
        for d in range(1, 367, 5):
            near = sub[np.abs(((sub.doy - d + 183) % 366) - 183) <= 15]
            if len(near):
                ref.loc[sub.index[(sub.doy >= d) & (sub.doy < d + 5)]] = near.poa.quantile(0.95)
    df["kt"] = (poa / ref).clip(0, 1.5).to_numpy()
    df["vt"] = valid_transitions(df.index, pd.Timedelta("15min"))
    return df, names


_DF: dict = {}


def _job(args):
    k, start, end, cond = args
    if "df" not in _DF:
        _DF["df"], _DF["names"] = load()
    df, names = _DF["df"], _DF["names"]
    w_df = df[(df.index >= start) & (df.index < end)]
    if w_df.index.normalize().nunique() < 0.7 * WINDOW or len(w_df) < 200:
        return k, cond, None
    w = build_window(w_df[names].to_numpy(), w_df[["kt"]].to_numpy() if cond == "cte" else None,
                     w_df.index, w_df["vt"].to_numpy(), BINS)
    r = analyse_window(w, S, Q, np.random.default_rng([641, k, 1 if cond == "cte" else 2]))
    return k, cond, {"adj": r.adj, "w_eff": r.te_eff, "kt_mean": float(w_df["kt"].mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    df, names = load()
    first, last = df.index.min().normalize(), df.index.max().normalize()
    starts = pd.date_range(first, last - pd.Timedelta(days=WINDOW - 1), freq=f"{STEP}D")
    tasks = [(k, s, s + pd.Timedelta(days=WINDOW), c) for k, s in enumerate(starts) for c in ("cte", "ute")]
    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, c, r in ex.map(_job, tasks, chunksize=4):
            res[(k, c)] = r
    keep = [k for k in range(len(starts)) if res[(k, "cte")] is not None and res[(k, "ute")] is not None]
    end = pd.DatetimeIndex([starts[k] + pd.Timedelta(days=WINDOW - 1) for k in keep])
    N = len(names)
    off = ~np.eye(N, dtype=bool)
    out, summary = {}, {"site": "PVDAQ Las Vegas (Andre Agassi Prep)", "systems": names, "windows": len(keep),
                        "conditioning": "empirical clear-sky index from campus POA (no diffuse sensor)"}
    rng = np.random.default_rng(641)
    for c in ("cte", "ute"):
        A = np.stack([res[(k, c)]["adj"] for k in keep])
        W = np.stack([res[(k, c)]["w_eff"] for k in keep])
        kt = np.array([res[(k, c)]["kt_mean"] for k in keep])
        dens = A[:, off].mean(1)
        tri = np.array([triangles(a) for a in A])
        nulls = [degree_preserving_samples(a, 100, rng) for a in A]
        lo = np.array([np.quantile([triangles(b) for b in s], 0.025) for s in nulls])
        hi = np.array([np.quantile([triangles(b) for b in s], 0.975) for s in nulls])
        mu = np.array([np.mean([triangles(b) for b in s]) for s in nulls])
        nm = node_metrics(A, W)
        L = WINDOW // STEP
        dk = (nm["out_degree"][L:] - nm["out_degree"][:-L]).ravel()
        ds = (nm["out_strength"][L:] - nm["out_strength"][:-L]).ravel()
        month_med = pd.Series(dens, index=end).groupby(end.month).median().round(2).to_dict()
        summary[c] = {"density_median": round(float(np.median(dens)), 3),
                      "spearman_density_vs_kt_mean": round(float(spearmanr(dens, kt).statistic), 3),
                      "density_by_month": month_med,
                      "triangles_within_degree_null_95": round(float(((tri >= lo) & (tri <= hi)).mean()), 3),
                      "r2_triangles_vs_null_mean": round(float(np.corrcoef(tri, mu)[0, 1] ** 2), 3) if np.std(tri) > 0 else None,
                      "r2_out_strength_change_on_degree_change": round(float(np.corrcoef(dk, ds)[0, 1] ** 2), 3)}
        out[c] = (dens, kt)
    d = ROOT / "results" / "phase7"
    (d / "pvdaq_replication.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))

    fig, ax = plt.subplots(2, 1, figsize=(9, 4.8), dpi=200, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(end, out["cte"][0], color="#2a78d6", lw=1.5, label="Conditional TE")
    ax[0].plot(end, out["ute"][0], color="#eb6834", lw=1.5, label="Unconditional TE")
    ax[0].set_title("Edge density, PVDAQ Las Vegas (5 systems, 28-day windows)", fontsize=8.5, loc="left")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot(end, out["cte"][1], color="#52514e", lw=1.2)
    ax[1].set_title("Window mean empirical clear-sky index", fontsize=8.5, loc="left")
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=7)
        a.grid(axis="y", color="#e5e4df", lw=0.5)
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase7_pvdaq_density.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
