"""Phase 7: evaluate held-out fault injection and the feature ablation (post-lock, locked settings).

Injection: for each method and scenario (type x severity x system, onset 2021-04-15), detection delay =
days from onset to the first alarm in [onset, onset + 56 d] (no precursor is possible); localized = that
first alarm is local and on the injected system; affected-system response = max standardized score
on the injected node within 56 days. Figure: affected-system response vs severity per method and
fault type, with the same systems and dates without injection as the reference.

Feature ablation: the local score built from degree only, strength only, turnover only, or all five
components (locked), on the original sequences and on the injected scenarios.

Run:  .venv/bin/python -m extensions.injection_eval
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from detection.core import alarms, assign_regimes, consecutive, fit_null, local_score, standardize
from evaluation.metrics import event_intervals, false_alarm_rate
from preprocessing.build_master import ROOT, load_config

METHODS = ["proposed", "pc_network", "ute_network", "pairwise_dte", "pr", "graph_distance"]
LABEL = {"proposed": "Conditional TE (proposed)", "pc_network": "Partial correlation", "ute_network": "Unconditional TE",
         "pairwise_dte": "Pairwise ΔTE", "pr": "Weather-corrected PR", "graph_distance": "Graph distance",
         "graphscope": "GraphScope"}
COLORS = {"proposed": "#2a78d6", "pc_network": "#1baf7a", "ute_network": "#eda100", "pairwise_dte": "#e87ba4",
          "pr": "#eb6834", "graph_distance": "#6250d6", "graphscope": "#52514e"}
FEATURES = {"combined (locked)": ("in_degree", "out_degree", "in_strength", "out_strength", "turnover"),
            "degree only": ("in_degree", "out_degree"), "strength only": ("in_strength", "out_strength"),
            "turnover only": ("turnover",)}
D_INJ = 56


def first_alarm(al: pd.DataFrame, onset, D):
    t = pd.DatetimeIndex(al["time"]) if len(al) else pd.DatetimeIndex([])
    k = (t >= onset) & (t <= onset + pd.Timedelta(days=D))
    return al[k].sort_values("time").iloc[0] if k.any() else None


def main() -> None:
    cfg = load_config()
    te, dc = cfg["te"], cfg["detector"]
    raw = dict(np.load(ROOT / "results" / "detection" / "raw_scores.npz"))
    end = pd.to_datetime(raw["window_end"])
    nodes = list(raw["nodes"])
    dev, base = raw["dev"], raw["base"]
    test = ~dev
    weather = pd.read_csv(ROOT / "results" / "detection" / "window_weather.csv", index_col=0)
    inj_dir = ROOT / "results" / "phase7" / "injected_heldout"
    meta = json.loads((inj_dir / "scenarios.json").read_text())
    scen = meta["scenarios"]
    inj = {sc["id"]: dict(np.load(inj_dir / f"{sc['id']}.npz")) for sc in scen}
    onset = pd.Timestamp(meta["onset"])

    def std(method_key, l):
        p = dc[method_key]
        reg = assign_regimes(weather, p["feature"], p["n_regimes"], dev)
        nul = fit_null(raw[method_key] if l is None else l, reg, base, p["n_regimes"], 4, 1000, np.random.default_rng(641))
        return reg, nul

    rows = []
    for m in METHODS:
        p = dc[m]
        reg, nul = std(m, None)
        for sc in scen:
            s = standardize(inj[sc["id"]][m], reg, nul)
            al = alarms(s[test], end[test], m, p["kappa"], p["m"], p.get("q", 0))
            fa = first_alarm(al, onset, D_INJ)
            ni = nodes.index(sc["node"])
            k = (end >= onset) & (end <= onset + pd.Timedelta(days=D_INJ))
            rows.append({"method": m, "kind": sc["kind"], "delta": sc["delta"], "node": sc["node"],
                         "detected": fa is not None, "delay_days": np.nan if fa is None else (fa["time"] - onset).days,
                         "localized": bool(fa is not None and fa["type"] == "local" and fa["node_index"] == ni),
                         "affected_max_s": np.nan if s.shape[1] == 1 else float(np.nanmax(s[k, ni]))})
    for sc in scen:
        cps = inj[sc["id"]]["graphscope"]
        t = end[cps]
        t = t[(t >= onset) & (t <= onset + pd.Timedelta(days=D_INJ))]
        rows.append({"method": "graphscope", "kind": sc["kind"], "delta": sc["delta"], "node": sc["node"],
                     "detected": len(t) > 0, "delay_days": (t.min() - onset).days if len(t) else np.nan,
                     "localized": False, "affected_max_s": np.nan})
    r = pd.DataFrame(rows)
    out = ROOT / "results" / "phase7"
    r.to_csv(out / "injection_heldout_results.csv", index=False)
    summ = r.groupby(["method", "kind", "delta"]).agg(detected=("detected", "sum"), localized=("localized", "sum"),
                                                     median_delay=("delay_days", "median"),
                                                     median_affected_s=("affected_max_s", "median")).reset_index()
    summ.to_csv(out / "injection_heldout_summary.csv", index=False)
    print(summ.pivot_table(index=["method"], columns=["kind", "delta"], values="detected").to_string())
    print()
    print(summ.pivot_table(index=["method"], columns=["kind", "delta"], values="localized").to_string())
    print()
    print(summ.pivot_table(index=["method"], columns=["kind", "delta"], values="median_affected_s").round(1).to_string())

    # figure: affected-system response vs severity, against the same systems and dates WITHOUT injection.
    # (Detection counts are uninformative here: at held-out false-alarm rates almost every method has
    # some alarm within 56 days of any date.)
    k = (end >= onset) & (end <= onset + pd.Timedelta(days=D_INJ))
    control = {}
    for m in METHODS:
        if raw[m].shape[1] == 1:
            continue
        reg, nul = std(m, None)
        s0 = standardize(raw[m], reg, nul)
        control[m] = float(np.median([np.nanmax(s0[k, nodes.index(n)]) for n in {sc["node"] for sc in scen}]))
    node_methods = [m for m in METHODS if m in control]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), dpi=200, sharey=True)
    for ax, kind in zip(axes, ["step", "gradual", "intermittent"]):
        for m in node_methods:
            g = r[(r.method == m) & (r.kind == kind)].groupby("delta")["affected_max_s"].median()
            ax.plot(g.index, g.to_numpy(), marker="o", ms=4, lw=1.6, color=COLORS[m], label=LABEL[m])
            ax.axhline(control[m], color=COLORS[m], lw=0.9, ls=":")
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 30], ["0.5", "1", "2", "5", "10", "20", "30"])
        ax.minorticks_off()
        ax.set_title(f"{kind.capitalize()} fault", fontsize=9, loc="left")
        ax.set_xticks([0.1, 0.3, 0.5], ["10%", "30%", "50%"], fontsize=7)
        ax.set_xlabel("Severity", fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#e5e4df", lw=0.5)
    axes[0].set_ylabel("Affected system: max standardized score\nwithin 56 days of onset (median of 3 systems)", fontsize=7)
    axes[-1].legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Injected faults in held-out windows (onset 15 Apr 2021). Dotted: same systems and dates without injection",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase7_fault_injection_response.png")
    plt.close(fig)
    pd.Series(control).rename("no_injection_median_max_s").to_csv(out / "injection_control.csv")

    # feature ablation
    seqs = np.load(ROOT / "results" / "networks" / "cte.npz")
    cons = consecutive(end, te["step_days"])
    p = dc["proposed"]
    iv = event_intervals(pd.read_csv(ROOT / cfg["data"]["events_path"]), dc["horizon_days"], te["window_days"])
    events = pd.read_csv(ROOT / cfg["data"]["events_path"])
    tg = events[events["usable_for_early_warning"] & (events["split"] == "test")]
    fa_rows = []
    for fname, comps in FEATURES.items():
        l0 = local_score(seqs["adj"], seqs["w_eff"], cons, base, comps)
        reg, nul = std("proposed", l0)
        s0 = standardize(l0, reg, nul)
        row = {"features": fname}
        for name, mask in (("dev", dev), ("test", test)):
            al = alarms(s0[mask], end[mask], "x", p["kappa"], p["m"], p["q"])
            row[f"fa_per_month_{name}"] = round(false_alarm_rate(al, end, mask, iv, te["step_days"])[2], 3)
        for e in tg.itertuples():
            on = pd.Timestamp(e.start_time).normalize()
            k = (end >= on) & (end <= on + pd.Timedelta(days=56))
            row[f"{e.event_id}_affected_max_s"] = round(float(np.nanmax(s0[k, nodes.index(e.nodes_affected)])), 2)
        det = loc = 0
        resp = []
        for sc in scen:
            l = local_score(inj[sc["id"]]["cte_adj"], inj[sc["id"]]["cte_w_eff"], cons, base, comps)
            s = standardize(l, reg, nul)
            al = alarms(s[test], end[test], "x", p["kappa"], p["m"], p["q"])
            fa = first_alarm(al, onset, D_INJ)
            ni = nodes.index(sc["node"])
            det += fa is not None
            loc += bool(fa is not None and fa["type"] == "local" and fa["node_index"] == ni)
            k = (end >= onset) & (end <= onset + pd.Timedelta(days=D_INJ))
            resp.append(np.nanmax(s[k, ni]))
        row.update({"injected_detected": f"{det}/{len(scen)}", "injected_localized": f"{loc}/{len(scen)}",
                    "injected_median_affected_s": round(float(np.median(resp)), 2)})
        fa_rows.append(row)
    fa_t = pd.DataFrame(fa_rows)
    fa_t.to_csv(out / "feature_ablation.csv", index=False)
    print()
    print(fa_t.to_string(index=False))


if __name__ == "__main__":
    main()
