"""Phase 6: select kappa, m, q and the regime definition for every method on DEVELOPMENT data only,
with one rule for all methods.

Targets (development): 18 injected local faults (3 types x 3 nodes x 2 onsets) and the two eligible
real development events (E05 HV outage 2019-11-12, E12 grid outage 2020-06-24).
Rule: among settings with false alarms <= FA_CEILING episodes per event-free month on the original
development stream, maximize the detection rate over the 20 targets. Ties: fewer false alarms,
then more localized injected faults, then larger kappa, then larger m.
H is fixed at 28 days (not selected: selecting it by detections only ever chooses the largest).
Injected faults count only alarms at or after onset (window [t0, t0 + D]): they have no precursor, so an
alarm before t0 is a false alarm, not a detection.

Run:  .venv/bin/python -m detection.select
"""
from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd

from detection.core import alarms, assign_regimes, fit_null, standardize
from evaluation.metrics import detect, event_intervals, false_alarm_rate
from preprocessing.build_master import ROOT, load_config

METHODS = ["proposed", "pc_network", "ute_network", "pairwise_dte", "pr", "graph_distance"]
FA_CEILING = 0.5
H = 28
GRID = {"feature": ["kt_sd", "kt_mean", "dfrac_mean"], "n_regimes": [2, 3],
        "kappa": [2.0, 2.5, 3.0, 3.5, 4.0], "m": [1, 2, 3], "q": [3, 4, 6]}
REAL_DEV = [("E05", "2019-11-12"), ("E12", "2020-06-24")]
N_BOOT, BLOCK = 1000, 4


def main() -> None:
    cfg = load_config()
    te = cfg["te"]
    raw = dict(np.load(ROOT / "results" / "detection" / "raw_scores.npz"))
    end = pd.to_datetime(raw["window_end"])
    nodes = list(raw["nodes"])
    dev = raw["dev"]
    weather = pd.read_csv(ROOT / "results" / "detection" / "window_weather.csv", index_col=0)
    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    iv = event_intervals(events, H, te["window_days"])
    inj_dir = ROOT / "results" / "detection" / "injected"
    scen = json.loads((inj_dir / "scenarios.json").read_text())["scenarios"]
    inj = {sc["id"]: dict(np.load(inj_dir / f"{sc['id']}.npz")) for sc in scen}
    n_targets = len(scen) + len(REAL_DEV)

    rows, best = [], {}
    for method in METHODS:
        site_level = raw[method].shape[1] == 1
        for feat, nreg in product(GRID["feature"], GRID["n_regimes"]):
            reg = assign_regimes(weather, feat, nreg, dev)
            rng = np.random.default_rng(641)
            l0 = raw[method]
            s0 = standardize(l0, reg, fit_null(l0, reg, raw["base"], nreg, BLOCK, N_BOOT, rng))
            s_inj = {}
            for sc in scen:
                d = inj[sc["id"]]
                s_inj[sc["id"]] = standardize(d[method], reg, fit_null(d[method], reg, d["base"], nreg, BLOCK, N_BOOT, rng))
            for kappa, m, q in product(GRID["kappa"], GRID["m"], GRID["q"] if not site_level else [0]):
                al0 = alarms(s0[dev], end[dev], method, kappa, m, q)
                fa, months, rate = false_alarm_rate(al0, end, dev, iv, te["step_days"])
                det, loc, leads = 0, 0, []
                for eid, onset in REAL_DEV:
                    r = detect(al0, pd.Timestamp(onset), H, te["window_days"])
                    det += r["detected"]
                    if r["detected"]:
                        leads.append(r["lead_days"])
                for sc in scen:
                    al = alarms(s_inj[sc["id"]][dev], end[dev], method, kappa, m, q)
                    r = detect(al, pd.Timestamp(sc["onset"]), 0, te["window_days"], nodes.index(sc["node"]))  # injected: no precursor possible
                    det += r["detected"]
                    loc += r["localized"]
                    if r["detected"]:
                        leads.append(r["lead_days"])
                rows.append({"method": method, "feature": feat, "n_regimes": nreg, "kappa": kappa, "m": m, "q": q,
                             "fa_episodes": fa, "fa_per_month": rate, "detected": det, "detection_rate": det / n_targets,
                             "localized_injected": loc, "median_lead_days": float(np.median(leads)) if leads else np.nan})
        t = pd.DataFrame([r for r in rows if r["method"] == method])
        ok = t[t["fa_per_month"] <= FA_CEILING]
        pick = ok.sort_values(["detection_rate", "fa_per_month", "localized_injected", "kappa", "m"],
                              ascending=[False, True, False, False, False]).iloc[0] if len(ok) else None
        best[method] = None if pick is None else {k: (v.item() if hasattr(v, "item") else v) for k, v in pick.items()}
        print(f"{method:<15}", "no setting meets the ceiling" if pick is None else
              f"{pick.feature}/{pick.n_regimes} kappa={pick.kappa} m={pick.m} q={pick.q}  det={pick.detected}/{n_targets} "
              f"fa/mo={pick.fa_per_month:.2f} localized={pick.localized_injected}/18 lead_med={pick.median_lead_days}")

    # GraphScope is parameter-free: report its development metrics with the same definitions
    gs0 = [t for t in json.loads((ROOT / "results" / "detection" / "graphscope_change_points.json").read_text())["change_point_window_ends"]]
    al_gs = pd.DataFrame({"method": "graphscope", "time": pd.to_datetime(gs0), "type": "site", "node_index": -1, "score": np.nan})
    al_gs_dev = al_gs[al_gs["time"].isin(end[dev])]
    fa, months, rate = false_alarm_rate(al_gs_dev, end, dev, iv, te["step_days"])
    det = sum(detect(al_gs_dev, pd.Timestamp(o), H, te["window_days"])["detected"] for _, o in REAL_DEV)
    for sc in scen:
        cps = inj[sc["id"]]["graphscope"]
        al = pd.DataFrame({"method": "graphscope", "time": end[cps], "type": "site", "node_index": -1, "score": np.nan})
        det += detect(al[al["time"].isin(end[dev])], pd.Timestamp(sc["onset"]), 0, te["window_days"])["detected"]
    best["graphscope"] = {"method": "graphscope", "fa_per_month": rate, "detected": int(det), "detection_rate": det / n_targets}
    print(f"{'graphscope':<15} parameter-free  det={det}/{n_targets} fa/mo={rate:.2f}")

    out = ROOT / "results" / "phase6"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "selection_grid.csv", index=False)
    (out / "selected.json").write_text(json.dumps({"rule": f"max detection rate s.t. FA <= {FA_CEILING}/month; H={H} d",
                                                    "n_targets": n_targets, "selected": best}, indent=2, default=float))


if __name__ == "__main__":
    main()
