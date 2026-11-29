"""Phase 7 sensitivity analysis (post-lock): one setting changed at a time from the locked configuration.

Variants: base (S = 999), lag 2, lag 3, bins 2, bins 4, window 21 d, window 35 d, FDR q 0.01, q 0.10,
z + temperature. Every variant rebuilds the conditional-TE sequence with S = 999 (FDR variants reuse
the base p-values) and re-runs the proposed detector with the LOCKED kappa / m / q / regime
definition, its own development null, and the same evaluation definitions.

Run:  .venv/bin/python -m extensions.sensitivity [--workers 8]
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from detection.core import alarms, assign_regimes, consecutive, event_free_mask, fit_null, local_score, standardize, window_weather
from evaluation.metrics import event_intervals, false_alarm_rate
from networks.build_sequences import SEED, node_frame, windows
from preprocessing.build_master import ROOT, load_config
from te.estimator import analyse_window, benjamini_hochberg, build_window

N_SUR = 999
VARIANTS = {
    "base_S999": {},
    "lag_2": {"lag": 2},
    "lag_3": {"lag": 3},
    "bins_2": {"n_bins": 2},
    "bins_4": {"n_bins": 4},
    "window_21": {"window_days": 21},
    "window_35": {"window_days": 35},
    "z_plus_temp": {"conditioning": ["kt", "dfrac", "temp"]},
}
FDR_VARIANTS = {"fdr_0.01": 0.01, "fdr_0.10": 0.10}

_DF: dict = {}


def _frame(cfg):
    key = tuple(cfg["te"]["conditioning"])
    if key not in _DF:
        df, nodes = node_frame(cfg)
        if "temp" in key and "temp" not in df:
            m = pd.read_parquet(ROOT / cfg["data"]["master_path"])
            df["temp"] = m.loc[~m["excluded"], "temp"].to_numpy()
        _DF[key] = (df, nodes)
    return _DF[key]


def _job(args):
    k, start, end, cfg, lag = args
    df, nodes = _frame(cfg)
    te = cfg["te"]
    w_df = df[(df.index >= start) & (df.index < end)]
    if w_df.index.normalize().nunique() < 0.7 * te["window_days"]:
        return k, None
    zc = te["conditioning"]
    w = build_window(w_df[nodes].to_numpy(), w_df[zc].to_numpy(), w_df.index, w_df["vt"].to_numpy(),
                     te["n_bins"], lag=lag)
    r = analyse_window(w, N_SUR, te["fdr_q"], np.random.default_rng([SEED, k, 1]))
    return k, {"w_eff": r.te_eff, "pval": r.pval, "adj": r.adj}


def build(cfg, lag, workers):
    df, nodes = _frame(cfg)
    wins = windows(df, cfg["te"]["window_days"], cfg["te"]["step_days"])
    tasks = [(k, s, e, cfg, lag) for k, (s, e) in enumerate(wins)]
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, r in ex.map(_job, tasks, chunksize=2):
            res[k] = r
    keep = [k for k in range(len(wins)) if res[k] is not None]
    end = pd.DatetimeIndex([wins[k][1] - pd.Timedelta(days=1) for k in keep])
    return end, {key: np.stack([res[k][key] for k in keep]) for key in ("w_eff", "pval", "adj")}, nodes


def evaluate(cfg, end, seq, nodes, events, master, base_cfg):
    te, dc = cfg["te"], base_cfg["detector"]
    p = dc["proposed"]
    dev = np.asarray(end.year.isin(cfg["data"]["dev_years"]))
    cons = consecutive(end, te["step_days"])
    base = dev & event_free_mask(end, events, te["window_days"])
    l = local_score(seq["adj"], seq["w_eff"], cons, base)
    weather = window_weather(end, master, te["window_days"])
    reg = assign_regimes(weather, p["feature"], p["n_regimes"], dev)
    s = standardize(l, reg, fit_null(l, reg, base, p["n_regimes"], 4, 1000, np.random.default_rng(641)))
    H, D = dc["horizon_days"], te["window_days"]
    iv = event_intervals(events, H, D)
    off = ~np.eye(len(nodes), dtype=bool)
    dens = seq["adj"][:, off].mean(1)
    L = max(1, te["window_days"] // te["step_days"])
    stab = [spearmanr(seq["w_eff"][t][off], seq["w_eff"][t - L][off]).statistic for t in range(L, len(end)) if dev[t]]
    out = {"windows": len(end), "dev_density_median": round(float(np.median(dens[dev])), 3),
           "dev_stability_rho": round(float(np.nanmedian(stab)), 3)}
    for name, mask in (("dev", dev), ("test", ~dev)):
        al = alarms(s[mask], end[mask], "proposed", p["kappa"], p["m"], p["q"])
        out[f"fa_per_month_{name}"] = round(false_alarm_rate(al, end, mask, iv, te["step_days"])[2], 3)
    tg = events[events["usable_for_early_warning"] & (events["split"] == "test")]
    for e in tg.itertuples():
        on = pd.Timestamp(e.start_time).normalize()
        k = (end >= on) & (end <= on + pd.Timedelta(days=56))
        out[f"{e.event_id}_affected_max_s"] = round(float(np.nanmax(s[k, nodes.index(e.nodes_affected)])), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    base_cfg = load_config()
    events = pd.read_csv(ROOT / base_cfg["data"]["events_path"])
    master = pd.read_parquet(ROOT / base_cfg["data"]["master_path"])
    master = master[~master["excluded"]]
    rows = []
    out = ROOT / "results" / "phase7"
    out.mkdir(parents=True, exist_ok=True)
    base_seq = None
    for name, ov in VARIANTS.items():
        t0 = time.time()
        cfg = copy.deepcopy(base_cfg)
        lag = ov.get("lag", 1)
        cfg["te"].update({k: v for k, v in ov.items() if k != "lag"})
        end, seq, nodes = build(cfg, lag, args.workers)
        r = {"variant": name, **evaluate(cfg, end, seq, nodes, events, master, base_cfg), "seconds": round(time.time() - t0)}
        rows.append(r)
        print(json.dumps(r), flush=True)
        if name == "base_S999":
            base_seq = (end, seq, nodes)
    end, seq, nodes = base_seq
    for name, q in FDR_VARIANTS.items():
        adj = np.stack([benjamini_hochberg(p, q) for p in seq["pval"]])
        s2 = dict(seq, adj=adj)
        cfg = copy.deepcopy(base_cfg)
        cfg["te"]["fdr_q"] = q
        r = {"variant": name, **evaluate(cfg, end, s2, nodes, events, master, base_cfg)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
