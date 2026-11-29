"""Phase 2 synthetic validation.

Three PV-like systems share an irradiance-like driver G = G_cs(time of day) * k(n), where the
clear-sky index k has a day-level level plus within-day AR(1) cloud persistence. Each system's
output is P_i = G * (1 + e_i), with system-specific AR(1) parts e_i. The only true directed link is
e_1 -> e_3 at lag 1. Unconditional TE should find spurious edges among all pairs (common driver);
TE conditioned on z = k(n+1) should recover only 1 -> 3. Both are run on raw power and on
power divided by measured irradiance, because coarse equal-frequency bins of raw power keep
almost only the shared driver.

Run:  .venv/bin/python -m te.synthetic
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing.build_master import ROOT
from te.estimator import analyse_window, build_window

PAIRS = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
TRUE = (0, 2)


def simulate(rng, n_days=28, per_day=40, coupling=0.6):
    t = np.arange(per_day)
    gcs = 1000 * np.sin(np.pi * (t + 1) / (per_day + 1))
    k, e = [], np.zeros((n_days * per_day, 3))
    for d in range(n_days):
        level = rng.uniform(0.35, 1.05)
        a = np.zeros(per_day)
        for s in range(1, per_day):
            a[s] = 0.85 * a[s - 1] + 0.12 * rng.normal()
        k.append(np.clip(level + a, 0.05, 1.2))
    k = np.concatenate(k)
    for n in range(1, len(k)):
        e[n, 0] = 0.8 * e[n - 1, 0] + 0.03 * rng.normal()
        e[n, 1] = 0.8 * e[n - 1, 1] + 0.03 * rng.normal()
        e[n, 2] = 0.5 * e[n - 1, 2] + coupling * e[n - 1, 0] + 0.03 * rng.normal()
    g = np.tile(gcs, n_days) * k
    p = g[:, None] * (1 + e) + 2.0 * rng.normal(size=e.shape)
    ts = pd.DatetimeIndex([pd.Timestamp("2020-01-01 07:00") + pd.Timedelta(days=d, minutes=15 * s)
                           for d in range(n_days) for s in range(per_day)])
    vt = np.ones(len(ts), dtype=bool)
    vt[per_day - 1::per_day] = False
    return ts, p, g, k, vt


def main(n_rep=30, n_bins=3, n_sur=499, q=0.05, seed=2026):
    rng = np.random.default_rng(seed)
    keys = [(sig, cond) for sig in ("power", "normalized") for cond in ("unconditional", "conditional")]
    det = {key: np.zeros((3, 3)) for key in keys}
    for _ in range(n_rep):
        ts, p, g, k, vt = simulate(rng)
        signals = {"power": p, "normalized": p / g[:, None]}   # normalized = output / measured irradiance
        for sig, cond in keys:
            w = build_window(signals[sig], None if cond == "unconditional" else k[:, None], ts, vt, n_bins=n_bins)
            det[(sig, cond)] += analyse_window(w, n_sur, q, rng).adj
    rate = {f"{sig}/{cond}": {f"{i+1}->{j+1}": det[(sig, cond)][i, j] / n_rep for i, j in PAIRS} for sig, cond in keys}

    out = ROOT / "results" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "synthetic_validation.json").write_text(json.dumps(
        {"settings": {"n_rep": n_rep, "n_bins": n_bins, "n_surrogates": n_sur, "fdr_q": q, "seed": seed,
                      "window_days": 28, "samples_per_day": 40}, "detection_rate": rate}, indent=2))

    labels = [f"{i+1}→{j+1}" + ("\n(true)" if (i, j) == TRUE else "") for i, j in PAIRS]
    x = np.arange(len(PAIRS))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200, sharey=True)
    colors = {"unconditional": "#eb6834", "conditional": "#2a78d6"}
    names = {"unconditional": "Unconditional TE", "conditional": "Conditional TE (z = clear-sky index)"}
    titles = {"power": "Node signal: raw power", "normalized": "Node signal: power ÷ irradiance"}
    for ax, sig in zip(axes, ("power", "normalized")):
        for cond, off in (("unconditional", -0.19), ("conditional", 0.19)):
            vals = [rate[f"{sig}/{cond}"][f"{i+1}->{j+1}"] for i, j in PAIRS]
            ax.bar(x + off, vals, width=0.36, color=colors[cond], label=names[cond], edgecolor="#fcfcfb", linewidth=1)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.axhline(q, color="#52514e", linewidth=0.8, linestyle=":")
        ax.text(len(PAIRS) - 0.5, q + 0.02, "q = 0.05", ha="right", va="bottom", fontsize=7, color="#52514e")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e5e4df", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(titles[sig], fontsize=9, loc="left")
        ax.set_xlabel("Directed pair (system i → system j)", fontsize=8)
    axes[0].set_ylabel(f"Share of {n_rep} runs with edge\ndetected (BH, q = 0.05)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Synthetic check: three systems, one shared driver, one true link (1→3)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "synthetic_validation.png")
    fig.savefig(ROOT / "figures" / "synthetic_validation.pdf")
    print(json.dumps(rate, indent=2))


if __name__ == "__main__":
    main()
