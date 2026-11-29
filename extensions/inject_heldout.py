"""Phase 7 fault injection into healthy HELD-OUT windows (post-lock extension; locked settings only).

Varies fault type (step, gradual, intermittent), severity delta in {0.1, 0.3, 0.5} and affected
system (M1_A, M3_A, M6_A; none of them in a held-out event). Onset 2021-04-15, a period with no
network event in the 56-day fault span or in any window touching it. For intermittent faults,
severity sets the final daily dropout probability (0.2 -> 0.2 + 0.6 * delta / 0.3, capped at 0.95)
and the block length scales with delta (1-3 h at 0.3).
Recomputes cte / ute / pc for the affected windows with the locked S = 2999 (a smaller S would
change BH edge admission in injected windows only and fake a structural change), rebuilds every method's raw scores, and saves
them with the injected windows' cte adjacency and weights (for the feature ablation).

Run:  .venv/bin/python -m extensions.inject_heldout [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from baselines.graphscope import graphscope
from baselines.pr import poa_series, pr_drop_score, window_pr
from detection.core import consecutive, event_free_mask, graph_distance_score, local_score, pairwise_delta_score
from detection.inject import affected_windows
from networks.build_sequences import SEED, node_frame
from networks.partial_corr import analyse_window_pc
from preprocessing.build_master import ROOT, load_config
from te.estimator import analyse_window, build_window

KINDS = ("step", "gradual", "intermittent")
NODES = ("M1_A", "M3_A", "M6_A")
SEVERITIES = (0.1, 0.3, 0.5)
ONSET = "2021-04-15"
RAMP_DAYS, SPAN_DAYS = 42, 56
N_SUR = 2999                     # same as the locked sequences, so injected windows are comparable


def inject(p: pd.Series, kind: str, delta: float, t0: pd.Timestamp, rng: np.random.Generator) -> pd.Series:
    p = p.copy()
    span = (p.index >= t0) & (p.index < t0 + pd.Timedelta(days=SPAN_DAYS))
    frac = np.clip((p.index[span] - t0).total_seconds() / (RAMP_DAYS * 86400), 0, 1)
    if kind == "step":
        p[span] *= 1 - delta
    elif kind == "gradual":
        p[span] *= 1 - delta * frac
    else:
        p_final = min(0.95, 0.2 + 0.6 * delta / 0.3)
        for d in p.index[span].normalize().unique():
            f = min(1.0, (d - t0).days / RAMP_DAYS)
            if rng.random() < 0.2 + (p_final - 0.2) * f:
                hrs = rng.uniform(1, 3) * delta / 0.3
                c = d + pd.Timedelta(hours=12.5 + rng.uniform(-1.5, 1.5))
                p[(p.index >= c - pd.Timedelta(hours=hrs / 2)) & (p.index < c + pd.Timedelta(hours=hrs / 2))] = 0.0
    return p


def scenarios():
    return [{"id": f"{k}_{n}_{d}", "kind": k, "node": n, "delta": d, "onset": ONSET}
            for k, n, d in product(KINDS, NODES, SEVERITIES)]


_S: dict = {}


def _frames(cfg):
    if "df" not in _S:
        m = pd.read_parquet(ROOT / cfg["data"]["master_path"])
        _S["master"] = m[~m["excluded"]].copy()
        _S["df"], _S["nodes"] = node_frame(cfg)
    return _S["master"], _S["df"], _S["nodes"]


def modified(cfg, sc):
    master, df, nodes = _frames(cfg)
    rng = np.random.default_rng(zlib.crc32(sc["id"].encode()))
    p = inject(master[f"p_{sc['node']}"], sc["kind"], sc["delta"], pd.Timestamp(sc["onset"]), rng)
    df = df.copy()
    df[sc["node"]] = (p / master["ghi"]).to_numpy()
    mm = master.copy()
    mm[f"p_{sc['node']}"] = p
    return df, mm, nodes


def _job(args):
    sc, k, seq, start, end, cfg = args
    key = sc["id"]
    if key not in _S:
        for old in [x for x in _S if x not in ("master", "df", "nodes")]:
            del _S[old]
        _S[key] = modified(cfg, sc)
    df, _, nodes = _S[key]
    te = cfg["te"]
    w_df = df[(df.index >= start) & (df.index < end)]
    rng = np.random.default_rng([SEED, k, {"cte": 1, "ute": 2, "pc": 3}[seq]])
    zc = te["conditioning"]
    if seq in ("cte", "ute"):
        w = build_window(w_df[nodes].to_numpy(), w_df[zc].to_numpy() if seq == "cte" else None,
                         w_df.index, w_df["vt"].to_numpy(), te["n_bins"])
        r = analyse_window(w, N_SUR, te["fdr_q"], rng)
        return sc["id"], k, seq, {"w": r.te, "w_eff": r.te_eff, "adj": r.adj}
    z = w_df[zc].to_numpy()
    ok = np.isfinite(z).all(1)
    r = analyse_window_pc(w_df[nodes].to_numpy()[ok], z[ok], w_df.index[ok], N_SUR, te["fdr_q"], rng)
    return sc["id"], k, seq, {"w": r.r, "w_eff": r.w_eff, "adj": r.adj}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    te = cfg["te"]
    seqs = {s: dict(np.load(ROOT / "results" / "networks" / f"{s}.npz")) for s in ("cte", "ute", "pc")}
    end = pd.to_datetime(seqs["cte"]["window_end"])
    starts = pd.to_datetime(seqs["cte"]["window_start"])
    raw = dict(np.load(ROOT / "results" / "detection" / "raw_scores.npz"))
    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    cons = consecutive(end, te["step_days"])
    base = raw["base"]                                  # development null, unchanged
    free = event_free_mask(end, events, te["window_days"])

    scs = scenarios()
    tasks = []
    for sc in scs:
        aff = affected_windows(end, sc["onset"], te["window_days"])
        assert free[aff].all(), "held-out injection span touches an event"
        sc["windows"] = aff.tolist()
        for k in aff:
            for seq in ("cte", "ute", "pc"):
                tasks.append((sc, int(k), seq, starts[k], starts[k] + pd.Timedelta(days=te["window_days"]), cfg))
    tasks.sort(key=lambda t: t[0]["id"])
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, (sid, k, seq, r) in enumerate(ex.map(_job, tasks, chunksize=4), 1):
            res[(sid, k, seq)] = r
            if n % 100 == 0:
                print(f"  {n}/{len(tasks)} window jobs, {time.time() - t0:.0f}s", flush=True)

    master, _, _ = _frames(cfg)
    dev_rows = master.index.year.isin(cfg["data"]["dev_years"])
    out = ROOT / "results" / "phase7" / "injected_heldout"
    out.mkdir(parents=True, exist_ok=True)
    for sc in scs:
        S = {s: {key: seqs[s][key].copy() for key in ("w", "w_eff", "adj")} for s in seqs}
        for k in sc["windows"]:
            for s in seqs:
                for key in S[s]:
                    S[s][key][k] = res[(sc["id"], k, s)][key]
        _, mm, _ = modified(cfg, sc)
        poa, _ = poa_series(mm, cfg, dev_rows)
        pr = window_pr(mm, poa, end, cfg["nodes"], te["window_days"], dev_rows)
        scores = {
            "proposed": local_score(S["cte"]["adj"], S["cte"]["w_eff"], cons, base),
            "pc_network": local_score(S["pc"]["adj"], S["pc"]["w_eff"], cons, base),
            "ute_network": local_score(S["ute"]["adj"], S["ute"]["w_eff"], cons, base),
            "pairwise_dte": pairwise_delta_score(S["ute"]["w"], cons, base),
            "graph_distance": graph_distance_score(S["cte"]["w_eff"], S["cte"]["adj"], cons),
            "pr": pr_drop_score(pr, end, te["step_days"]),
        }
        np.savez_compressed(out / f"{sc['id']}.npz", graphscope=np.array(graphscope(S["cte"]["adj"])),
                            cte_adj=S["cte"]["adj"], cte_w_eff=S["cte"]["w_eff"], **scores)
    (out / "scenarios.json").write_text(json.dumps({"onset": ONSET, "span_days": SPAN_DAYS, "n_surrogates": N_SUR,
                                                    "scenarios": scs}, indent=2))
    print(f"wrote {len(scs)} scenarios  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
