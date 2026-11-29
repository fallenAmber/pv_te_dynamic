"""Phase 7 null ablation (post-lock): weather-stratified null (locked) vs a single global null.

Same raw scores, same locked kappa / m / q per method; only the null changes (one regime).
Reports development and held-out false-alarm episodes per event-free month, held-out detections,
and the affected node's maximum standardized score in the 8 weeks after each held-out onset.

Run:  .venv/bin/python -m extensions.null_ablation
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from detection.core import alarms, assign_regimes, fit_null, standardize
from evaluation.metrics import detect, event_intervals, false_alarm_rate
from preprocessing.build_master import ROOT, load_config

METHODS = ["proposed", "pc_network", "ute_network", "pairwise_dte", "pr", "graph_distance"]


def main() -> None:
    cfg = load_config()
    te, dc = cfg["te"], cfg["detector"]
    H, D = dc["horizon_days"], te["window_days"]
    raw = dict(np.load(ROOT / "results" / "detection" / "raw_scores.npz"))
    end = pd.to_datetime(raw["window_end"])
    nodes = list(raw["nodes"])
    dev = raw["dev"]
    test = ~dev
    weather = pd.read_csv(ROOT / "results" / "detection" / "window_weather.csv", index_col=0)
    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    iv = event_intervals(events, H, D)
    targets = events[events["usable_for_early_warning"] & (events["split"] == "test")]
    rows = []
    for m in METHODS:
        p = dc[m]
        for null_kind in ("stratified", "global"):
            if null_kind == "stratified":
                reg, nreg = assign_regimes(weather, p["feature"], p["n_regimes"], dev), p["n_regimes"]
            else:
                reg, nreg = np.zeros(len(end), dtype=int), 1
            s = standardize(raw[m], reg, fit_null(raw[m], reg, raw["base"], nreg, 4, 1000, np.random.default_rng(641)))
            row = {"method": m, "null": null_kind}
            for name, mask in (("dev", dev), ("test", test)):
                al = alarms(s[mask], end[mask], m, p["kappa"], p["m"], p.get("q", 0))
                row[f"fa_per_month_{name}"] = round(false_alarm_rate(al, end, mask, iv, te["step_days"])[2], 3)
                if name == "test":
                    row["test_detected"] = sum(detect(al, pd.Timestamp(e.start_time).normalize(), H, D)["detected"]
                                               for e in targets.itertuples())
            if s.shape[1] > 1:
                resp = []
                for e in targets.itertuples():
                    on = pd.Timestamp(e.start_time).normalize()
                    k = (end >= on) & (end <= on + pd.Timedelta(days=56))
                    resp.append(round(float(np.nanmax(s[k, nodes.index(e.nodes_affected)])), 2))
                row["affected_node_max_s_after"] = resp
            rows.append(row)
    t = pd.DataFrame(rows)
    out = ROOT / "results" / "phase7"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "null_ablation.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
