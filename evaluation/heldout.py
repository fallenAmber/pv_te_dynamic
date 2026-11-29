"""Phase 6 held-out evaluation. Pre-specified: this file is part of the v1.0-locked commit.

For every method, the settings selected on development data (config [detector.<method>]) are applied:
regimes from development quantiles, null fitted on event-free development windows, alarms on the
evaluated period. Targets are the events in data/events.csv with usable_for_early_warning in that
split. Metrics (evaluation/metrics.py): detection within [onset - H, onset + D], lead time,
localization (first alarm local and on the affected node), false-alarm episodes per event-free month,
and the chance probability of a detection given that false-alarm rate:
    P_chance = 1 - exp(-FA_rate * (H + D) / 30.44).
Lead times are compared with a paired Wilcoxon signed-rank test only if at least 6 events are
detected by both methods; otherwise they are reported descriptively (decided before the run).
Writes results/<period>/ and one diagnostic panel per event in figures/.

Run (once, after the lock):  .venv/bin/python -m evaluation.heldout --period test
Dry run of the code path:    .venv/bin/python -m evaluation.heldout --period dev
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from detection.core import alarms, assign_regimes, fit_null, standardize
from evaluation.metrics import detect, event_intervals, false_alarm_rate
from preprocessing.build_master import ROOT, load_config

NODE_METHODS = ["proposed", "pc_network", "ute_network", "pairwise_dte", "pr"]
SITE_METHODS = ["graph_distance"]
LABEL = {"proposed": "Conditional TE network (proposed)", "pc_network": "Partial-correlation network",
         "ute_network": "Unconditional TE network (ablation)", "pairwise_dte": "Pairwise ΔTE (prior)",
         "pr": "Weather-corrected PR", "graph_distance": "Graph distance", "graphscope": "GraphScope"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["dev", "test"], required=True)
    args = ap.parse_args()
    cfg = load_config()
    te, det_cfg = cfg["te"], cfg["detector"]
    H, D, step = det_cfg["horizon_days"], te["window_days"], te["step_days"]
    raw = dict(np.load(ROOT / "results" / "detection" / "raw_scores.npz"))
    end = pd.to_datetime(raw["window_end"])
    nodes = list(raw["nodes"])
    dev = raw["dev"]
    years = cfg["data"]["dev_years"] if args.period == "dev" else cfg["data"]["test_years"]
    period = np.asarray(end.year.isin(years))
    weather = pd.read_csv(ROOT / "results" / "detection" / "window_weather.csv", index_col=0)
    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    iv = event_intervals(events, H, D)
    targets = events[events["usable_for_early_warning"] & (events["split"] == args.period)]

    all_alarms, scores_std, ev_rows, sum_rows = [], {}, [], []
    for method in NODE_METHODS + SITE_METHODS:
        p = det_cfg[method]
        reg = assign_regimes(weather, p["feature"], p["n_regimes"], dev)
        rng = np.random.default_rng(641)
        s = standardize(raw[method], reg, fit_null(raw[method], reg, raw["base"], p["n_regimes"], 4, 1000, rng))
        scores_std[method] = s
        all_alarms.append(alarms(s[period], end[period], method, p["kappa"], p["m"], p.get("q", 0)))
    gs = json.loads((ROOT / "results" / "detection" / "graphscope_change_points.json").read_text())
    gs_t = pd.to_datetime(gs["change_point_window_ends"])
    gs_al = pd.DataFrame({"method": "graphscope", "time": gs_t, "type": "site", "node_index": -1, "score": np.nan})
    all_alarms.append(gs_al[gs_al["time"].isin(end[period])])
    al = pd.concat(all_alarms, ignore_index=True)

    for method, a in al.groupby("method", sort=False):
        fa, months, rate = false_alarm_rate(a, end, period, iv, step)
        chance = 1 - np.exp(-rate * (H + D) / 30.44)
        dets = []
        for _, e in targets.iterrows():
            node = e["nodes_affected"]
            ni = nodes.index(node) if node in nodes else None
            r = detect(a, pd.Timestamp(e["start_time"]).normalize(), H, D, ni)
            ev_rows.append({"method": method, "event": e["event_id"], "node": node, **r})
            dets.append(r)
        sum_rows.append({"method": method, "label": LABEL[method], "events": len(dets),
                         "detected": sum(d["detected"] for d in dets),
                         "localized": sum(d["localized"] for d in dets),
                         "median_lead_days": float(np.nanmedian([d["lead_days"] for d in dets])) if any(d["detected"] for d in dets) else np.nan,
                         "fa_episodes": fa, "event_free_months": round(months, 1), "fa_per_month": round(rate, 3),
                         "chance_detection_prob": round(float(chance), 3)})
    # empty methods (no alarms at all) still need a row
    for method in NODE_METHODS + SITE_METHODS + ["graphscope"]:
        if method not in {r["method"] for r in sum_rows}:
            for _, e in targets.iterrows():
                ev_rows.append({"method": method, "event": e["event_id"], "node": e["nodes_affected"],
                                "detected": False, "lead_days": np.nan, "localized": False})
            sum_rows.append({"method": method, "label": LABEL[method], "events": len(targets), "detected": 0,
                             "localized": 0, "median_lead_days": np.nan, "fa_episodes": 0,
                             "event_free_months": np.nan, "fa_per_month": 0.0, "chance_detection_prob": 0.0})
    ev = pd.DataFrame(ev_rows)
    summ = pd.DataFrame(sum_rows)

    # paired lead-time comparison vs the proposed method
    tests = []
    for method in summ["method"]:
        if method == "proposed":
            continue
        a = ev[ev.method == "proposed"].set_index("event")["lead_days"]
        b = ev[ev.method == method].set_index("event")["lead_days"]
        both = a.notna() & b.reindex(a.index).notna()
        n = int(both.sum())
        if n >= 6:
            stat = wilcoxon(a[both], b.reindex(a.index)[both])
            tests.append({"vs": method, "n_matched": n, "test": "wilcoxon", "p": float(stat.pvalue)})
        else:
            tests.append({"vs": method, "n_matched": n, "test": "descriptive (n < 6)", "p": np.nan})

    out = ROOT / "results" / ("heldout" if args.period == "test" else "heldout_dryrun_dev")
    out.mkdir(parents=True, exist_ok=True)
    al.to_csv(out / "alarms.csv", index=False)
    ev.to_csv(out / "event_results.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "lead_time_tests.csv", index=False)
    print(summ.to_string(index=False))
    print()
    print(ev.pivot(index="method", columns="event", values="lead_days").to_string())

    # diagnostic panels
    master = pd.read_parquet(ROOT / cfg["data"]["master_path"], columns=[f"p_{n}" for n in nodes] + ["ghi"])
    for _, e in targets.iterrows():
        on = pd.Timestamp(e["start_time"]).normalize()
        node = e["nodes_affected"]
        ni = nodes.index(node) if node in nodes else None
        lo, hi = on - pd.Timedelta(weeks=16), on + pd.Timedelta(weeks=12)
        k = (end >= lo) & (end <= hi)
        fig, ax = plt.subplots(5, 1, figsize=(8.5, 9), dpi=200, sharex=True,
                               gridspec_kw={"height_ratios": [1.1, 1, 1, 1.6, 0.5]})
        day = master.loc[lo:hi].resample("D").sum()
        if ni is not None:
            ax[0].plot(day.index, day[f"p_{node}"] / 4, color="#2a78d6", lw=1.2, label=f"{node} (affected)")
            others = [f"p_{n}" for n in nodes if n != node]
            ax[0].plot(day.index, day[others].median(1) / 4, color="#52514e", lw=1.0, label="median of other nodes")
            ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
        else:
            ax[0].plot(day.index, day[[f"p_{n}" for n in nodes]].median(1) / 4, color="#52514e", lw=1.0, label="median of all nodes")
            ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
        ax[0].set_title("Daily energy (kWh)", fontsize=8, loc="left")
        for a_, m_, t_ in [(ax[1], "pr", "Weather-corrected PR drop, standardized (affected node; median of nodes if site-wide)"),
                           (ax[2], "pairwise_dte", "Pairwise ΔTE score / partial-correlation score, standardized (affected node)")]:
            pick = (lambda x: x[:, ni]) if ni is not None else (lambda x: np.nanmedian(x, axis=1))
            if True:
                a_.plot(end[k], pick(scores_std[m_][k]), color="#eb6834" if m_ == "pr" else "#1baf7a", lw=1.2,
                        label=LABEL[m_])
                if m_ == "pairwise_dte":
                    a_.plot(end[k], pick(scores_std["pc_network"][k]), color="#6250d6", lw=1.2, label=LABEL["pc_network"])
                a_.axhline(cfg["detector"][m_]["kappa"], color="#52514e", lw=0.7, ls=":")
                a_.legend(frameon=False, fontsize=6.5, loc="upper left")
            a_.set_title(t_, fontsize=8, loc="left")
        s = scores_std["proposed"][k]
        ax[3].pcolormesh(mdates.date2num(end[k].to_pydatetime()), np.arange(len(nodes)), s.T,
                         cmap="Blues", vmin=0, vmax=max(4, float(np.nanmax(s))), shading="nearest")
        ax[3].set_yticks(np.arange(len(nodes)), [n + (" ◀" if n == node else "") for n in nodes], fontsize=6)
        ax[3].invert_yaxis()
        ax[3].set_title("Proposed local scores s_i(t), 12 nodes", fontsize=8, loc="left")
        site = al[(al.method == "proposed") & (al.type == "site")]["time"]
        ax[4].vlines(site[(site >= lo) & (site <= hi)], 0, 1, color="#e34948", lw=2)
        loc_al = al[(al.method == "proposed") & (al.type == "local")]
        ax[4].vlines(loc_al["time"][(loc_al.time >= lo) & (loc_al.time <= hi)], 0, 0.5, color="#2a78d6", lw=2)
        ax[4].set_yticks([])
        ax[4].set_title("Proposed alarms (red = site-wide, blue = local)", fontsize=8, loc="left")
        for a_ in ax:
            a_.axvline(on, color="#e34948", lw=1.0)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            a_.tick_params(labelsize=6.5)
        ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
        fig.suptitle(f"{e['event_id']}: {e['event_type']} — site {e['systems_affected']} ({node}); onset {on.date()} (red line)",
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        tag = "heldout" if args.period == "test" else "dryrun"
        fig.savefig(ROOT / "figures" / f"{tag}_{e['event_id']}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
