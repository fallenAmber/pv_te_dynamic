"""Phase 5: compute every method's raw score stream over all windows, in one format.

Raw scores l[t, i] (or l[t, 0] for site-level methods) are saved; regime standardization and
alarm thresholds are applied in Phase 6, identically for all methods. Standardization bases use
event-free DEVELOPMENT windows only. Only development-period summaries are printed here.

Methods
  proposed        local score on the conditional-TE sequence
  pc_network      the identical detector on the partial-correlation sequence
  ute_network     the identical detector on the unconditional-TE sequence (Phase 7 ablation)
  pairwise_dte    prior-pipeline pairwise change in unconditional TE, node = max over incident pairs
  pr              weather-corrected PR drop (Dierauf et al. 2013)
  graph_distance  Frobenius distance between consecutive conditional-TE weight matrices (site level)
  graphscope      GraphScope change points on the conditional-TE adjacency sequence (parameter-free)

Run:  .venv/bin/python -m detection.build_scores
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from baselines.graphscope import graphscope
from baselines.pr import poa_series, pr_drop_score, window_pr
from detection.core import (consecutive, event_free_mask, graph_distance_score, local_score,
                            pairwise_delta_score, window_weather)
from preprocessing.build_master import ROOT, load_config


def main() -> None:
    cfg = load_config()
    te = cfg["te"]
    seqs = {s: np.load(ROOT / "results" / "networks" / f"{s}.npz") for s in ("cte", "ute", "pc")}
    end = pd.to_datetime(seqs["cte"]["window_end"])
    for s in seqs.values():
        assert (pd.to_datetime(s["window_end"]) == end).all()
    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    dev = np.asarray(end.year.isin(cfg["data"]["dev_years"]))
    cons = consecutive(end, te["step_days"])
    base = dev & event_free_mask(end, events, te["window_days"])

    master = pd.read_parquet(ROOT / cfg["data"]["master_path"])
    master = master[~master["excluded"]]
    dev_rows = master.index.year.isin(cfg["data"]["dev_years"])

    scores = {
        "proposed": local_score(seqs["cte"]["adj"], seqs["cte"]["w_eff"], cons, base),
        "pc_network": local_score(seqs["pc"]["adj"], seqs["pc"]["w_eff"], cons, base),
        "ute_network": local_score(seqs["ute"]["adj"], seqs["ute"]["w_eff"], cons, base),
        "pairwise_dte": pairwise_delta_score(seqs["ute"]["w"], cons, base),
        "graph_distance": graph_distance_score(seqs["cte"]["w_eff"], seqs["cte"]["adj"], cons),
    }
    poa, geom = poa_series(master, cfg, dev_rows)
    pr = window_pr(master, poa, end, cfg["nodes"], te["window_days"], dev_rows)
    scores["pr"] = pr_drop_score(pr, end, te["step_days"])

    gs_starts = graphscope(seqs["cte"]["adj"])
    weather = window_weather(end, master, te["window_days"])

    out = ROOT / "results" / "detection"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw_scores.npz", window_end=np.array([str(e.date()) for e in end]),
                        nodes=seqs["cte"]["nodes"], dev=dev, base=base, cons=cons, pr_wc=pr, **scores)
    weather.to_csv(out / "window_weather.csv")
    (out / "graphscope_change_points.json").write_text(json.dumps(
        {"change_point_window_ends": [str(end[t].date()) for t in gs_starts]}, indent=2))
    (out / "pr_poa_fit.json").write_text(json.dumps(geom, indent=2))

    print(f"windows={len(end)} dev={dev.sum()} event-free dev baseline={base.sum()} consecutive={cons.sum()}")
    print("PR POA model:", geom)
    for k, v in scores.items():
        d = v[dev & cons]
        print(f"{k:<15} shape={v.shape}  dev finite share={np.isfinite(d).mean():.2f}  dev median={np.nanmedian(d):+.2f}")
    n_dev_cp = sum(dev[t] for t in gs_starts)
    print(f"GraphScope: {n_dev_cp} change points in {dev.sum()} development windows")


if __name__ == "__main__":
    main()
