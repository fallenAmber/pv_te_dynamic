"""
plotting.py

Shared figure-generation functions. Both DKASC and PVDAQ scripts call
these instead of maintaining separate plotting code, so figure style
stays consistent across the manuscript.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save(fig, out_dir: Path, name: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")
    return path


def plot_te_heatmap(te_val: pd.DataFrame, te_sig: pd.DataFrame, out_dir: Path,
                     site_label: str = "", alpha: float = 0.05):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7))
    ann = len(te_val) <= 12
    sns.heatmap(te_val, cmap="YlOrRd", ax=a1, annot=ann, fmt=".3f",
                linewidths=0.4, cbar_kws={"label": "TE [bits]", "shrink": 0.8})
    a1.set(title="All TE edges\nTE(row->col)", xlabel="Target", ylabel="Source")

    masked = te_val.where(te_sig, np.nan)
    sns.heatmap(masked, cmap="YlOrRd", ax=a2, annot=ann, fmt=".3f",
                linewidths=0.4, mask=~te_sig,
                cbar_kws={"label": "TE [bits]", "shrink": 0.8})
    a2.set(title=f"Significant TE only (alpha={alpha})\nTE(row->col)",
           xlabel="Target", ylabel="Source")

    fig.suptitle(f"Transfer Entropy Matrix — {site_label}", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "TE_heatmap.png")


def plot_te_asymmetry(asym: pd.DataFrame, out_dir: Path, site_label: str = ""):
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(asym, cmap="RdBu_r", center=0, ax=ax,
                annot=len(asym) <= 12, fmt=".3f", linewidths=0.4,
                cbar_kws={"label": "DeltaTE [bits]", "shrink": 0.8})
    ax.set(title=f"TE Asymmetry — {site_label}\nRed=row drives col | Blue=col drives row",
           xlabel="Target", ylabel="Source")
    fig.tight_layout()
    return _save(fig, out_dir, "TE_asymmetry.png")


def plot_network_metrics(metrics: pd.DataFrame, out_dir: Path, site_label: str = ""):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#E53935" if v > 0 else "#1E88E5" for v in metrics["net"]]
    a1.bar(metrics.index, metrics["net"], color=colors, edgecolor="black", alpha=0.85)
    a1.axhline(0, color="black", lw=1.5)
    a1.set(title="Net Information Flow\nRed=SOURCE  Blue=SINK", ylabel="Net Flow [bits]", xlabel="System")
    a1.tick_params(axis="x", rotation=45, labelsize=9)
    a1.grid(axis="y", alpha=0.3)

    sc = a2.scatter(metrics["in"], metrics["out"], c=metrics["net"], cmap="RdBu_r",
                     s=120, edgecolors="black", lw=0.7,
                     vmin=-metrics["net"].abs().max(), vmax=metrics["net"].abs().max())
    lim = max(metrics[["in", "out"]].values.max() * 1.1, 0.01)
    a2.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.4)
    for sys_id, row in metrics.iterrows():
        a2.annotate(sys_id, (row["in"], row["out"]), fontsize=8)
    plt.colorbar(sc, ax=a2, label="Net [bits]", shrink=0.8)
    a2.set(title="Out vs In strength", xlabel="In [bits]", ylabel="Out [bits]")
    a2.grid(alpha=0.3)

    fig.suptitle(f"TE Network: Source & Sink Analysis — {site_label}", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "TE_network_metrics.png")


def plot_normal_vs_fault(te_normal: np.ndarray, te_fault: np.ndarray, out_dir: Path,
                          t_stat: float, t_pval: float, ks_stat: float, ks_pval: float):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))

    sns.kdeplot(te_normal, ax=a1, fill=True, alpha=0.4, label=f"Normal (mean={te_normal.mean():.4f})")
    sns.kdeplot(te_fault, ax=a1, fill=True, alpha=0.4, label=f"Fault-adjacent (mean={te_fault.mean():.4f})")
    a1.axvline(te_normal.mean(), ls="--", color="C0")
    a1.axvline(te_fault.mean(), ls="--", color="C1")
    a1.set(title=f"t={t_stat:.2f}, p={t_pval:.2e}\nKS D={ks_stat:.3f}, p={ks_pval:.2e}",
           xlabel="Transfer Entropy [bits]")
    a1.legend(fontsize=9)

    sns.violinplot(data=[te_normal, te_fault], ax=a2)
    a2.set_xticks([0, 1])
    a2.set_xticklabels(["Normal", "Fault-adjacent"])
    a2.set_ylabel("Transfer Entropy [bits]")
    delta = te_fault.mean() - te_normal.mean()
    a2.set_title(f"Delta = {delta:+.4f} bits")

    fig.suptitle("TE Distribution: Normal vs Fault-Adjacent Periods", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "TE_normal_vs_fault.png")
