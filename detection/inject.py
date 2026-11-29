"""Phase 6: fault injection into event-free DEVELOPMENT periods, for tuning the local alarm.

The development years contain no local fault with an observed onset, so local-alarm thresholds
are tuned on injected faults. Each scenario modifies one node's active power from onset t0 for
56 days; every window touching that span is recomputed for all three network sequences with the
same per-window seeds as the original build, and all method scores are rebuilt.

Fault types (severity delta = 0.3, fixed for tuning; Phase 7 varies it):
  step          P' = (1 - delta) P from t0
  gradual       P' = (1 - delta * min(1, (t - t0) / 42 days)) P
  intermittent  on each day from t0, with probability rising 0.2 -> 0.8 over 42 days, output is
                set to zero for one contiguous 1-3 h block centred near solar noon (as sites 10, 12)
Nodes: M1_A (site 16A), M3_A (site 14), M6_A (site 7), on three different meters and none of them
in a held-out event. Onsets: 2019-07-15 and 2020-09-01 (8 event-free weeks before and after).

Run:  .venv/bin/python -m detection.inject [--workers 8]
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
from networks.build_sequences import SEED, node_frame
from networks.partial_corr import analyse_window_pc
from preprocessing.build_master import ROOT, load_config
from te.estimator import analyse_window, build_window

KINDS = ("step", "gradual", "intermittent")
NODES = ("M1_A", "M3_A", "M6_A")
ONSETS = ("2019-07-15", "2020-09-01")
DELTA, RAMP_DAYS, SPAN_DAYS = 0.3, 42, 56


def inject_power(p: pd.Series, kind: str, t0: pd.Timestamp, rng: np.random.Generator) -> pd.Series:
    p = p.copy()
    span = (p.index >= t0) & (p.index < t0 + pd.Timedelta(days=SPAN_DAYS))
    frac = np.clip((p.index[span] - t0).total_seconds() / (RAMP_DAYS * 86400), 0, 1)
    if kind == "step":
        p[span] *= 1 - DELTA
    elif kind == "gradual":
        p[span] *= 1 - DELTA * frac
    elif kind == "intermittent":
        idx = p.index[span]
        days = idx.normalize().unique()
        for d in days:
            f = min(1.0, (d - t0).days / RAMP_DAYS)
            if rng.random() < 0.2 + 0.6 * f:
                hrs = rng.uniform(1, 3)
                centre = d + pd.Timedelta(hours=12.5 + rng.uniform(-1.5, 1.5))
                blk = (p.index >= centre - pd.Timedelta(hours=hrs / 2)) & (p.index < centre + pd.Timedelta(hours=hrs / 2))
                p[blk] = 0.0
    else:
        raise ValueError(kind)
    return p


def scenarios():
    return [{"id": f"{k}_{n}_{o}", "kind": k, "node": n, "onset": o} for k, n, o in product(KINDS, NODES, ONSETS)]


_STATE: dict = {}


def _frames(cfg):
    if "base" not in _STATE:
        m = pd.read_parquet(ROOT / cfg["data"]["master_path"])
        _STATE["master"] = m[~m["excluded"]].copy()
        _STATE["base"], _STATE["nodes"] = node_frame(cfg)
    return _STATE["master"], _STATE["base"], _STATE["nodes"]


def modified(cfg, sc):
    master, df, nodes = _frames(cfg)
    rng = np.random.default_rng(zlib.crc32(sc["id"].encode()))
    p = inject_power(master[f"p_{sc['node']}"], sc["kind"], pd.Timestamp(sc["onset"]), rng)
    df = df.copy()
    df[sc["node"]] = (p / master["ghi"]).to_numpy()
    mm = master.copy()
    mm[f"p_{sc['node']}"] = p
    return df, mm, nodes


def _window_job(args):
    sc, k, seq, start, end, cfg = args
    key = ("mod", sc["id"])
    if key not in _STATE:
        _STATE.clear() if len(_STATE) > 8 else None
        _STATE[key] = modified(cfg, sc)
    df, _, nodes = _STATE[key]
    te = cfg["te"]
    w_df = df[(df.index >= start) & (df.index < end)]
    rng = np.random.default_rng([SEED, k, {"cte": 1, "ute": 2, "pc": 3}[seq]])
    zc = te["conditioning"]
    if seq in ("cte", "ute"):
        w = build_window(w_df[nodes].to_numpy(), w_df[zc].to_numpy() if seq == "cte" else None,
                         w_df.index, w_df["vt"].to_numpy(), te["n_bins"])
        r = analyse_window(w, te["n_surrogates"], te["fdr_q"], rng)
        return sc["id"], k, seq, {"w": r.te, "w_eff": r.te_eff, "adj": r.adj}
    z = w_df[zc].to_numpy()
    ok = np.isfinite(z).all(1)
    r = analyse_window_pc(w_df[nodes].to_numpy()[ok], z[ok], w_df.index[ok], te["n_surrogates"], te["fdr_q"], rng)
    return sc["id"], k, seq, {"w": r.r, "w_eff": r.w_eff, "adj": r.adj}


def affected_windows(end: pd.DatetimeIndex, onset: str, window_days: int) -> np.ndarray:
    t0 = pd.Timestamp(onset)
    start = end - pd.Timedelta(days=window_days - 1)
    return np.flatnonzero((start < t0 + pd.Timedelta(days=SPAN_DAYS)) & (end >= t0))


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
    dev = raw["dev"]
    cons = consecutive(end, te["step_days"])
    base0 = dev & event_free_mask(end, events, te["window_days"])

    scs = scenarios()
    tasks = []
    for sc in scs:
        aff = affected_windows(end, sc["onset"], te["window_days"])
        sc["windows"] = aff.tolist()
        assert base0[aff[1:]].all(), f"{sc['id']} touches a non-event-free window"
        for k in aff:
            for seq in ("cte", "ute", "pc"):
                tasks.append((sc, int(k), seq, starts[k], starts[k] + pd.Timedelta(days=te["window_days"]), cfg))
    t0 = time.time()
    res: dict = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n_done, (sid, k, seq, r) in enumerate(ex.map(_window_job, tasks, chunksize=1), 1):
            res[(sid, k, seq)] = r
            if n_done % 50 == 0:
                print(f"  {n_done}/{len(tasks)} window jobs, {time.time() - t0:.0f}s", flush=True)

    master, _, _ = _frames(cfg)
    dev_rows = master.index.year.isin(cfg["data"]["dev_years"])
    out = ROOT / "results" / "detection" / "injected"
    out.mkdir(parents=True, exist_ok=True)
    for sc in scs:
        S = {s: {key: seqs[s][key].copy() for key in ("w", "w_eff", "adj")} for s in seqs}
        for k in sc["windows"]:
            for s in seqs:
                for key in ("w", "w_eff", "adj"):
                    S[s][key][k] = res[(sc["id"], k, s)][key]
        base = base0.copy()
        base[sc["windows"]] = False
        if sc["windows"][-1] + 1 < len(base):
            base[sc["windows"][-1] + 1] = False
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
        gs = graphscope(S["cte"]["adj"])
        np.savez_compressed(out / f"{sc['id']}.npz", base=base, graphscope=np.array(gs), **scores)
    meta = [{k: v for k, v in sc.items()} for sc in scs]
    (out / "scenarios.json").write_text(json.dumps({"delta": DELTA, "ramp_days": RAMP_DAYS, "span_days": SPAN_DAYS,
                                                    "scenarios": meta}, indent=2))
    print(f"wrote {len(scs)} scenarios to results/detection/injected/  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
