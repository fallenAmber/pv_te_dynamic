"""Phase 2 feasibility study on development years only (2019-2020, excluded windows removed).

For each configuration (node signal, window length, bins, conditioning set), windows are
non-overlapping calendar blocks. Per window: transitions T, joint cells, samples per cell,
share of occupied cells with count < 5, BH edge density (empirical surrogate p-values, and a
z-score approximation that is not limited by 1/(S+1)), and effective TE for all 132 pairs.
Stability = Spearman correlation of the 132 effective-TE values between adjacent windows.

Run:  .venv/bin/python -m te.feasibility --stage signal
      .venv/bin/python -m te.feasibility --stage grid --signal <name>
"""
from __future__ import annotations

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from preprocessing.build_master import ROOT, load_config, valid_transitions
from te.estimator import benjamini_hochberg, build_window, surrogate_te, te_matrix

COND_SETS = {"none": [], "z1": ["kt"], "z1_z0": ["kt", "kt_prev"], "z1_temp": ["kt", "temp"],
             "z1_df": ["kt", "dfrac"], "z1_df_temp": ["kt", "dfrac", "temp"]}


def dev_frame(cfg: dict) -> pd.DataFrame:
    m = pd.read_parquet(ROOT / cfg["data"]["master_path"])
    m = m[(m["split"] == "dev") & ~m["excluded"]].copy()
    return m


def signal_frame(m: pd.DataFrame, nodes: list[str], signal: str) -> pd.DataFrame:
    p = m[[f"p_{n}" for n in nodes]].to_numpy()
    if signal == "power":
        vals = p
        keep = np.ones(len(m), dtype=bool)
    elif signal == "power_over_ghi":
        vals = p / m["ghi"].to_numpy()[:, None]
        keep = np.ones(len(m), dtype=bool)
    elif signal == "pr_gti":
        vals = m[[f"pr_{n}" for n in nodes]].to_numpy()
        keep = m["pr_complete"].to_numpy()
    else:
        raise ValueError(signal)
    out = pd.DataFrame(vals[keep], index=m.index[keep], columns=nodes)
    sub = m.loc[keep]
    out["kt"] = sub["kt"].to_numpy()
    out["temp"] = sub["temp"].to_numpy()
    out["dfrac"] = sub["dfrac"].to_numpy()
    out["vt"] = valid_transitions(out.index, pd.Timedelta("15min"))
    prev = np.r_[np.nan, out["kt"].to_numpy()[:-1]]
    out["kt_prev"] = np.where(np.r_[False, out["vt"].to_numpy()[:-1]], prev, np.nan)
    return out


def run_config(df: pd.DataFrame, nodes: list[str], window_days: int, n_bins: int, cond: str,
               n_sur: int, q: float, rng: np.random.Generator) -> dict:
    start = df.index.min().normalize()
    blocks = ((df.index.normalize() - start).days // window_days).to_numpy()
    rows, vecs = [], []
    zc = COND_SETS[cond]
    n_z_vars = len(zc)
    cells = n_bins ** 3 * n_bins ** n_z_vars
    for b_id in np.unique(blocks):
        w_df = df[blocks == b_id]
        if w_df.index.normalize().nunique() < 0.7 * window_days:
            continue
        w = build_window(w_df[nodes].to_numpy(), w_df[zc].to_numpy() if zc else None, w_df.index,
                         w_df["vt"].to_numpy(), n_bins)
        T = len(w.x_now)
        te = te_matrix(w)
        sur = surrogate_te(w, n_sur, rng)
        smean, ssd = sur.mean(0), sur.std(0, ddof=1)
        p_emp = (1 + (sur >= te[None] - 1e-12).sum(0)) / (n_sur + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_z = norm.sf((te - smean) / ssd)
        offdiag = ~np.eye(len(nodes), dtype=bool)
        p_emp[~offdiag] = np.nan
        p_z[~offdiag] = np.nan
        # occupied-cell sparsity for one representative pair per target (source = next node)
        sparse = []
        for j in range(len(nodes)):
            i = (j + 1) % len(nodes)
            idx = ((w.x_now[:, j] * w.n_z + w.z_code) * n_bins + w.x_next[:, j]) * n_bins + w.x_now[:, i]
            cnt = np.bincount(idx, minlength=cells)
            occ = cnt[cnt > 0]
            sparse.append((occ < 5).mean())
        eff = (te - smean)[offdiag]
        vecs.append(eff)
        rows.append({"start": str(w_df.index.min().date()), "T": T, "samples_per_cell": T / cells,
                     "sparse_occupied_share": float(np.mean(sparse)),
                     "density_emp": float(benjamini_hochberg(p_emp, q)[offdiag].mean()),
                     "density_z": float(benjamini_hochberg(p_z, q)[offdiag].mean()),
                     "median_te_eff": float(np.median(eff)), "median_bias": float(np.median(smean[offdiag]))})
    stab = [spearmanr(a, b).statistic for a, b in zip(vecs[:-1], vecs[1:])]
    w = pd.DataFrame(rows)
    return {"window_days": window_days, "n_bins": n_bins, "cond": cond, "n_windows": len(w), "joint_cells": cells,
            "median_T": float(w["T"].median()), "median_samples_per_cell": float(w["samples_per_cell"].median()),
            "sparse_occupied_share": float(w["sparse_occupied_share"].median()),
            "edge_density_emp": float(w["density_emp"].median()), "edge_density_z": float(w["density_z"].median()),
            "stability_rho": float(np.median(stab)) if stab else float("nan"),
            "median_te_eff": float(w["median_te_eff"].median()), "median_bias_bits": float(w["median_bias"].median()),
            "min_p": 1 / (n_sur + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["signal", "grid"], required=True)
    ap.add_argument("--signal", default="power_over_ghi")
    ap.add_argument("--n-sur", type=int, default=None)
    ap.add_argument("--conds", default="none,z1,z1_df,z1_df_temp")
    args = ap.parse_args()
    cfg = load_config()
    nodes = [n["node"] for n in cfg["nodes"]]
    m = dev_frame(cfg)
    rng = np.random.default_rng(641)
    out = ROOT / "results" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.stage == "signal":
        S = args.n_sur or 999
        for sig in ["power", "power_over_ghi", "pr_gti"]:
            df = signal_frame(m, nodes, sig)
            r = run_config(df, nodes, 14, 3, "z1", S, cfg["te"]["fdr_q"], rng)
            r["signal"] = sig
            r["rows"] = len(df)
            rows.append(r)
            print(json.dumps(r))
        pd.DataFrame(rows).to_csv(out / "feasibility_signal.csv", index=False)
    else:
        S = args.n_sur or 199
        df = signal_frame(m, nodes, args.signal)
        for wd, b, c in product([7, 14, 21, 28], [2, 3, 4], args.conds.split(",")):
            r = run_config(df, nodes, wd, b, c, S, cfg["te"]["fdr_q"], rng)
            r["signal"] = args.signal
            rows.append(r)
            print(f"{wd:>2}d b={b} {c:<8} T={r['median_T']:>6.0f} cells={r['joint_cells']:>4} "
                  f"n/cell={r['median_samples_per_cell']:>6.1f} sparse={r['sparse_occupied_share']:.2f} "
                  f"dens_z={r['edge_density_z']:.2f} stab={r['stability_rho']:+.2f} bias={r['median_bias_bits']:.3f}",
                  flush=True)
        pd.DataFrame(rows).to_csv(out / f"feasibility_grid_{args.signal}.csv", index=False)


if __name__ == "__main__":
    main()
