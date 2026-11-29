"""Phase 4: exploratory degree-level analysis on DEVELOPMENT windows only (window end <= 2020-12-31).

Outputs
  figures/phase4_node_heatmaps_{seq}.png   in/out degree and strength, 12 nodes x windows
  figures/phase4_global.png               edge density, turnover, triangles, degree correlation
  results/phase4/global_null.csv          triangles / degree correlation vs degree-preserving null
  results/phase4/degree_dominance.csv     how much structural change degree explains
  results/phase4/events.csv               per event: localized / spread / absent, per sequence
  results/phase4/weather_check.csv        structural change vs weather change, per sequence

Change between windows uses lag L = window_days / step_days (non-overlapping comparison, t vs t-4).

Run:  .venv/bin/python -m networks.explore
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

from networks.metrics import (degree_correlation, degree_preserving_samples, global_series,
                              incident_turnover, node_metrics, triangles)
from preprocessing.build_master import ROOT, load_config

SEQS = {"cte": "Conditional TE", "ute": "Unconditional TE", "pc": "Partial correlation"}
COLORS = {"cte": "#2a78d6", "ute": "#eb6834", "pc": "#1baf7a"}
SEQ_CMAP = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
DEV_EVENTS = [("2019-05-09", "Site 17 inverter replaced", "solid"),
              ("2019-11-12", "HV outage + cleaning (planned, dotted)", "solid"),
              ("2019-11-15", "", "dotted"),
              ("2020-06-24", "Grid outage", "solid")]
EVENTS_FOR_TABLE = [("E01", "2019-05-09", "local", "M4_B", "site 17 inverter replaced (node returns from zero output)"),
                    ("E05", "2019-11-12", "site_wide", "all", "HV transformer outage, all PV offline 7 days"),
                    ("E06", "2019-11-15", "site_wide", "all", "annual cleaning (planned)"),
                    ("E12", "2020-06-24", "site_wide", "all", "general power outage")]


def load_dev(seq: str, cfg: dict):
    z = np.load(ROOT / "results" / "networks" / f"{seq}.npz")
    end = pd.to_datetime(z["window_end"])
    k = end.year.isin(cfg["data"]["dev_years"])
    return end[k], z["adj"][k], z["w_eff"][k], list(z["nodes"])


def robust_z(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    med = np.nanmedian(base, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(base - med), axis=0)
    return (x - med) / np.where(mad > 0, mad, np.nan)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def mark_events(ax, label=False):
    for d, name, ls in DEV_EVENTS:
        ax.axvline(pd.Timestamp(d), color=MUTED, linewidth=0.8, linestyle=ls)
        if label:
            ax.text(pd.Timestamp(d), 1.02, name, transform=ax.get_xaxis_transform(), rotation=0,
                    fontsize=6, color=MUTED, ha="left", va="bottom")


def heatmaps(seq, end, nm, labels):
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), dpi=200, sharex=True)
    titles = {"in_degree": "In-degree", "out_degree": "Out-degree", "in_strength": "In-strength (bits)",
              "out_strength": "Out-strength (bits)"}
    x = mdates.date2num(end.to_pydatetime())
    for ax, key in zip(axes, titles):
        im = ax.pcolormesh(np.r_[x, x[-1] + 7] - 3.5, np.arange(len(labels) + 1), nm[key].T, cmap=SEQ_CMAP,
                           shading="flat")
        ax.set_yticks(np.arange(len(labels)) + 0.5, labels, fontsize=6)
        ax.invert_yaxis()
        ax.set_title(titles[key], fontsize=8, loc="left", color=INK)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        cb.ax.tick_params(labelsize=6, colors=MUTED)
        cb.outline.set_visible(False)
        for d, _, ls in DEV_EVENTS:
            ax.axvline(mdates.date2num(pd.Timestamp(d)), color="#eb6834", linewidth=1.0, linestyle=ls)
        ax.tick_params(labelsize=6, colors=MUTED)
    axes[0].text(0, 1.25, "Orange lines: development events (dotted = planned). Windows labelled by end date.",
                 transform=axes[0].transAxes, fontsize=7, color=MUTED)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle(f"{SEQS[seq]}: node degree and strength, development windows 2019–2020", fontsize=10,
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / f"phase4_node_heatmaps_{seq}.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    L = cfg["te"]["window_days"] // cfg["te"]["step_days"]
    site = {n["node"]: n["site"] for n in cfg["nodes"]}
    rng = np.random.default_rng(641)
    out = ROOT / "results" / "phase4"
    out.mkdir(parents=True, exist_ok=True)

    master = pd.read_parquet(ROOT / cfg["data"]["master_path"], columns=["kt", "dfrac", "excluded"])
    master = master[~master["excluded"]]

    glob, null_rows, dom_rows, ev_rows, wx_rows = {}, [], [], [], []
    for seq in SEQS:
        end, A, W, nodes = load_dev(seq, cfg)
        labels = [f"{n} (site {site[n]})" for n in nodes]
        nm = node_metrics(A, W)
        nm_turn = incident_turnover(A, L)
        heatmaps(seq, end, nm, labels)
        g = global_series(A, L)
        g["density"] = g["edges"] / (len(nodes) * (len(nodes) - 1))
        glob[seq] = (end, g)

        # degree-preserving null for triangles and degree correlation
        tri_null, dc_null = [], []
        for a in A:
            s = degree_preserving_samples(a, 100, rng)
            tri_null.append([triangles(b) for b in s])
            dc_null.append([degree_correlation(b) for b in s])
        tri_null, dc_null = np.array(tri_null), np.array(dc_null)
        for name, obs, nul in [("triangles", g["triangles"], tri_null), ("degree_corr", g["degree_corr"], dc_null)]:
            lo, hi = np.nanquantile(nul, 0.025, axis=1), np.nanquantile(nul, 0.975, axis=1)
            ok = np.isfinite(obs) & np.isfinite(lo)
            within = ((obs >= lo) & (obs <= hi))[ok].mean()
            mu = np.nanmean(nul, axis=1)
            r2 = np.corrcoef(obs[ok], mu[ok])[0, 1] ** 2 if ok.sum() > 2 and np.std(obs[ok]) > 0 else np.nan
            null_rows.append({"sequence": seq, "metric": name, "windows": int(ok.sum()),
                              "share_within_null_95": round(float(within), 3),
                              "r2_obs_vs_degree_null_mean": round(float(r2), 3),
                              "median_obs": round(float(np.nanmedian(obs)), 3),
                              "median_null": round(float(np.nanmedian(mu)), 3)})
        if seq == "cte":
            g["tri_lo"], g["tri_hi"] = np.nanquantile(tri_null, 0.025, 1), np.nanquantile(tri_null, 0.975, 1)

        # degree dominance at node level: does strength change carry anything beyond degree change?
        for d in ("in", "out"):
            dk = (nm[f"{d}_degree"][L:] - nm[f"{d}_degree"][:-L]).ravel()
            ds = (nm[f"{d}_strength"][L:] - nm[f"{d}_strength"][:-L]).ravel()
            r2 = np.corrcoef(dk, ds)[0, 1] ** 2 if np.std(dk) > 0 and np.std(ds) > 0 else np.nan
            dom_rows.append({"sequence": seq, "direction": d,
                             "r2_strength_change_on_degree_change": round(float(r2), 3)})
        tt = np.abs(nm_turn[L:]).ravel()
        dk_all = (np.abs(nm["in_degree"][L:] - nm["in_degree"][:-L]) + np.abs(nm["out_degree"][L:] - nm["out_degree"][:-L])).ravel()
        dom_rows.append({"sequence": seq, "direction": "turnover",
                         "r2_turnover_on_abs_degree_change": round(float(np.corrcoef(dk_all, tt)[0, 1] ** 2), 3),
                         "share_turnover_not_from_degree": round(float(1 - dk_all.sum() / tt.sum()), 3)})

        # event classification: max robust z over windows whose end falls in [onset, onset + window)
        changes = {key: np.abs(nm[key][L:] - nm[key][:-L]) for key in nm}
        changes["turnover"] = nm_turn[L:]
        t_end = end[L:]
        away = np.ones(len(t_end), dtype=bool)
        for _, d, *_ in EVENTS_FOR_TABLE:
            away &= np.abs((t_end - pd.Timestamp(d)).days) > cfg["te"]["window_days"] + 7
        for eid, d, scope, node, desc in EVENTS_FOR_TABLE:
            on = pd.Timestamp(d)
            win = (t_end >= on) & (t_end < on + pd.Timedelta(days=cfg["te"]["window_days"]))
            if not win.any():
                continue
            zmax = np.max(np.stack([np.nanmax(robust_z(changes[k][win], changes[k][away]), axis=0)
                                    for k in changes]), axis=0)
            flagged = [nodes[i] for i in np.flatnonzero(zmax > 3)]
            n_flag = len(flagged)
            pattern = "absent" if n_flag == 0 else ("localized" if n_flag <= 2 else "spread")
            gz = robust_z(g["turnover"][L:][win], g["turnover"][L:][away])
            ev_rows.append({"sequence": seq, "event": eid, "onset": d, "expected": scope, "node": node,
                            "description": desc, "pattern": pattern, "nodes_z_gt_3": " ".join(flagged),
                            "n_nodes_z_gt_3": n_flag,
                            "max_global_turnover_z": round(float(np.nanmax(gz)), 2),
                            "expected_node_flagged": (node in flagged) if node != "all" else None})

        # weather check: does structural change follow weather change?
        wx = []
        for e in end:
            sl = master.loc[e - pd.Timedelta(days=cfg["te"]["window_days"] - 1): e + pd.Timedelta(hours=23, minutes=59)]
            wx.append([sl["kt"].std(), sl["dfrac"].mean()])
        wx = np.array(wx)
        dwx = np.abs(wx[L:] - wx[:-L])
        turn = g["turnover"][L:]
        dden = np.abs(g["density"][L:] - g["density"][:-L])
        for i, name in enumerate(["kt_variability", "diffuse_fraction"]):
            wx_rows.append({"sequence": seq, "weather_change": name,
                            "spearman_with_edge_turnover": round(float(spearmanr(dwx[:, i], turn).statistic), 3),
                            "spearman_with_density_change": round(float(spearmanr(dwx[:, i], dden).statistic), 3)})

    pd.DataFrame(null_rows).to_csv(out / "global_null.csv", index=False)
    pd.DataFrame(dom_rows).to_csv(out / "degree_dominance.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(out / "events.csv", index=False)
    pd.DataFrame(wx_rows).to_csv(out / "weather_check.csv", index=False)

    # global figure
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), dpi=200, sharex=True)
    panels = [("density", "Edge density"), ("turnover", f"Edge turnover vs {L} windows earlier (Jaccard distance)"),
              ("triangles", "Triangles (undirected projection); shaded = conditional TE, degree-preserving null 95%"), ("degree_corr", "Degree–degree correlation (undirected projection)")]
    for ax, (key, title) in zip(axes, panels):
        for seq in SEQS:
            end, g = glob[seq]
            ax.plot(end, g[key], color=COLORS[seq], linewidth=1.5, label=SEQS[seq])
        if key == "triangles":
            end, g = glob["cte"]
            ax.fill_between(end, g["tri_lo"], g["tri_hi"], color=COLORS["cte"], alpha=0.15, linewidth=0)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        mark_events(ax, label=(key == "density"))
        style(ax)
    axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.12))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Global network metrics, development windows 2019–2020", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase4_global.png")
    plt.close(fig)

    for name, rows in [("global_null", null_rows), ("degree_dominance", dom_rows), ("events", ev_rows), ("weather_check", wx_rows)]:
        print(f"\n== {name}")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
