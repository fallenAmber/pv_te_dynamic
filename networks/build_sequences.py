"""Phase 3: build the three network sequences over the full period with identical windows.

  cte   conditional TE    I(x_i(n); x_j(n+1) | x_j(n), z(n+1)), directed
  ute   unconditional TE  I(x_i(n); x_j(n+1) | x_j(n)), directed
  pc    partial correlation of residuals after regressing on z, lag 0, undirected

Windows: [start, start + window_days), starts every step_days from the first day of data.
Each window is labelled by its END date (last day included), so a network at t uses data up
to t only. Rows flagged `excluded` are dropped. Windows with < 70% of days present are skipped.
Every window uses its own seeded generator (seed + window index), so the run is reproducible
and parallel. Saves raw weights, effective weights, p-values and adjacency to results/networks/.

Run:  .venv/bin/python -m networks.build_sequences --seq cte [--workers 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from networks.partial_corr import analyse_window_pc
from preprocessing.build_master import ROOT, load_config, valid_transitions
from te.estimator import analyse_window, build_window

SEED = 641


def node_frame(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    te = cfg["te"]
    nodes = [n["node"] for n in cfg["nodes"]]
    m = pd.read_parquet(ROOT / cfg["data"]["master_path"])
    m = m[~m["excluded"]].copy()
    if te["node_signal"] != "power_over_ghi":
        raise ValueError("only power_over_ghi is implemented")
    df = pd.DataFrame(m[[f"p_{n}" for n in nodes]].to_numpy() / m["ghi"].to_numpy()[:, None],
                      index=m.index, columns=nodes)
    for c in te["conditioning"]:
        df[c] = m[c].to_numpy()
    df["vt"] = valid_transitions(df.index, pd.Timedelta(cfg["preprocessing"]["resample"]))
    return df, nodes


def windows(df: pd.DataFrame, window_days: int, step_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    first, last = df.index.min().normalize(), df.index.max().normalize()
    out, s = [], first
    while s + pd.Timedelta(days=window_days - 1) <= last:
        out.append((s, s + pd.Timedelta(days=window_days)))
        s += pd.Timedelta(days=step_days)
    return out


def _one(args):
    k, seq, start, end, cfg = args
    df, nodes = node_frame_cached(cfg)
    te = cfg["te"]
    w_df = df[(df.index >= start) & (df.index < end)]
    if w_df.index.normalize().nunique() < 0.7 * te["window_days"]:
        return k, None
    rng = np.random.default_rng([SEED, k, {"cte": 1, "ute": 2, "pc": 3}[seq]])
    zc = te["conditioning"]
    if seq in ("cte", "ute"):
        w = build_window(w_df[nodes].to_numpy(), w_df[zc].to_numpy() if seq == "cte" else None,
                         w_df.index, w_df["vt"].to_numpy(), te["n_bins"])
        r = analyse_window(w, te["n_surrogates"], te["fdr_q"], rng)
        return k, {"w": r.te, "w_eff": r.te_eff, "sur_mean": r.sur_mean, "pval": r.pval, "adj": r.adj,
                   "n": r.n_transitions}
    z = w_df[zc].to_numpy()
    ok = np.isfinite(z).all(1)
    r = analyse_window_pc(w_df[nodes].to_numpy()[ok], z[ok], w_df.index[ok], te["n_surrogates"], te["fdr_q"], rng)
    return k, {"w": r.r, "w_eff": r.w_eff, "sur_mean": r.sur_mean, "pval": r.pval, "adj": r.adj, "n": r.n_rows}


_CACHE: dict = {}


def node_frame_cached(cfg):
    if "df" not in _CACHE:
        _CACHE["df"] = node_frame(cfg)
    return _CACHE["df"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["cte", "ute", "pc"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    te = cfg["te"]
    df, nodes = node_frame(cfg)
    wins = windows(df, te["window_days"], te["step_days"])
    t0 = time.time()
    tasks = [(k, args.seq, s, e, cfg) for k, (s, e) in enumerate(wins)]
    res: dict = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in ex.map(_one, tasks, chunksize=1):
            res[k] = r
            if len(res) % 20 == 0:
                print(f"  {args.seq}: {len(res)}/{len(wins)} windows, {time.time() - t0:.0f}s", flush=True)
    keep = [k for k in range(len(wins)) if res[k] is not None]
    N = len(nodes)
    out = {
        "window_start": np.array([str(wins[k][0].date()) for k in keep]),
        "window_end": np.array([str((wins[k][1] - pd.Timedelta(days=1)).date()) for k in keep]),
        "nodes": np.array(nodes),
    }
    for key in ("w", "w_eff", "sur_mean", "pval", "adj"):
        out[key] = np.stack([res[k][key] for k in keep]).reshape(len(keep), N, N)
    out["n"] = np.array([res[k]["n"] for k in keep])
    d = ROOT / "results" / "networks"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{args.seq}.npz", **out)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"sequence": args.seq, "git_commit": commit,
            "config_sha256": hashlib.sha256((ROOT / "config" / "config.toml").read_bytes()).hexdigest(),
            "te_settings": te, "n_windows": len(keep), "skipped": len(wins) - len(keep), "seconds": round(time.time() - t0)}
    (d / f"{args.seq}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote results/networks/{args.seq}.npz  windows={len(keep)} skipped={len(wins) - len(keep)}  "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
