"""EXPLORATORY (not pre-specified; written after the held-out run).

For each held-out event and node-level method: the first window end at or after onset - 28 d where
the AFFECTED node's own standardized score exceeds that method's locked kappa, within onset + 56 d.
Uses only the locked settings; changes nothing that was pre-specified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from detection.core import assign_regimes, fit_null, standardize
from preprocessing.build_master import ROOT, load_config

METHODS = ["proposed", "pc_network", "ute_network", "pairwise_dte", "pr"]


def main() -> None:
    cfg = load_config()
    raw = dict(np.load(ROOT / "results" / "detection" / "raw_scores.npz"))
    end = pd.to_datetime(raw["window_end"])
    nodes = list(raw["nodes"])
    weather = pd.read_csv(ROOT / "results" / "detection" / "window_weather.csv", index_col=0)
    ev = pd.read_csv(ROOT / cfg["data"]["events_path"])
    ev = ev[ev["usable_for_early_warning"] & (ev["split"] == "test")]
    rows = []
    for m in METHODS:
        p = cfg["detector"][m]
        reg = assign_regimes(weather, p["feature"], p["n_regimes"], raw["dev"])
        s = standardize(raw[m], reg, fit_null(raw[m], reg, raw["base"], p["n_regimes"], 4, 1000, np.random.default_rng(641)))
        for _, e in ev.iterrows():
            on = pd.Timestamp(e["start_time"]).normalize()
            i = nodes.index(e["nodes_affected"])
            k = np.flatnonzero((end >= on - pd.Timedelta(days=28)) & (end <= on + pd.Timedelta(days=56)))
            hit = [t for t in k if s[t, i] > p["kappa"]]
            pre = s[(end >= on - pd.Timedelta(days=84)) & (end < on), i]
            post = s[(end >= on) & (end <= on + pd.Timedelta(days=56)), i]
            rows.append({"method": m, "event": e["event_id"], "node": e["nodes_affected"],
                         "first_cross_lead_days": (on - end[hit[0]]).days if hit else np.nan,
                         "max_s_12wk_before": round(float(np.nanmax(pre)), 2),
                         "max_s_8wk_after": round(float(np.nanmax(post)), 2), "kappa": p["kappa"]})
    t = pd.DataFrame(rows)
    out = ROOT / "results" / "heldout"
    t.to_csv(out / "exploratory_affected_node.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
