"""Method figure for the final report: the pipeline from raw power to alarms, drawn from the project's own data.

Panels (left to right): 1 twelve systems under one sky, 2 rank bins, 3 sliding windows,
4 a real surrogate test for one edge, 5 real networks from three seasons, 6 node scores and an alarm.
A band underneath shows the locked evaluation design.

Run from the repository root:  .venv/bin/python report/make_method_figure.py
Writes figures/method_pipeline.pdf and figures/method_pipeline.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from networks.build_sequences import node_frame, windows  # noqa: E402
from preprocessing.build_master import load_config  # noqa: E402
from te.estimator import build_window, surrogate_te, te_matrix  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
})

DEEP, GREEN, MOSS, PALE, CORAL, GOLD, INK, GREY = (
    "#0B2B22", "#1F6B52", "#8DC63F", "#EEF4EC", "#E07A5F", "#F2B705", "#26302C", "#8A948F")
SITES = {"M1_A": "16A", "M2_C": "18", "M3_A": "14", "M4_A": "8", "M4_B": "17", "M4_C": "9A",
         "M5_A": "3", "M5_B": "12", "M5_C": "11", "M6_A": "7", "M6_B": "13", "M7_A": "10"}

cfg = load_config()
te_cfg = cfg["te"]
df, nodes = node_frame(cfg)
net = np.load(ROOT / "results/networks/cte.npz")
ends = pd.to_datetime(net["window_end"])
off = ~np.eye(12, dtype=bool)
dens = net["adj"][:, off].mean(1)

# ---------------------------------------------------------------- data for the panels
day = "2020-04-20"                                  # a clear autumn day at Alice Springs
d = df.loc[day]

# real surrogate test for the strongest edge in one dense development window
k_win = int(np.argmin(np.abs(ends - pd.Timestamp("2020-04-27")).to_numpy()))
wins = {str((e - pd.Timedelta(days=1)).date()): (s, e) for s, e in windows(df, te_cfg["window_days"], te_cfg["step_days"])}
s0, e0 = wins[str(ends[k_win].date())]
w_df = df[(df.index >= s0) & (df.index < e0)]
W = build_window(w_df[nodes].to_numpy(), w_df[te_cfg["conditioning"]].to_numpy(), w_df.index,
                 w_df["vt"].to_numpy(), te_cfg["n_bins"])
obs = te_matrix(W)
eff = net["w_eff"][k_win].copy()
eff[~off] = -np.inf
i_src, j_tgt = np.unravel_index(np.argmax(eff), eff.shape)
sur = surrogate_te(W, te_cfg["n_surrogates"], np.random.default_rng(641))[:, i_src, j_tgt]
p_val = (1 + (sur >= obs[i_src, j_tgt]).sum()) / (len(sur) + 1)

# three seasons of networks: summer (sparse), autumn, winter (dense), development years
dev = ends.year <= 2020
pick = [int(np.argmin(np.abs(ends - pd.Timestamp(t)).to_numpy())) for t in ("2019-02-25", "2019-05-06", "2019-09-09")]

# node scores in one held-out window, standardised against the development years (median and MAD)
sc = np.load(ROOT / "results/detection/raw_scores.npz", allow_pickle=True)
prop = sc["proposed"].astype(float)
med = np.nanmedian(prop[sc["dev"]], axis=0)
mad = 1.4826 * np.nanmedian(np.abs(prop[sc["dev"]] - med), axis=0)
zsc = (prop - med) / np.where(mad > 0, mad, np.nan)
cand = [t for t in range(len(zsc)) if not sc["dev"][t] and np.isfinite(zsc[t]).all()
        and (zsc[t] > 2).sum() == 1 and np.sort(zsc[t])[-2] < 1.4]
t_alarm = cand[len(cand) // 2]

# ---------------------------------------------------------------- canvas
FW, FH = 7.06, 2.95
fig = plt.figure(figsize=(FW, FH), dpi=300)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis("off")
BOLD = dict(fontname="cmb10")

PW, PY, PH = 1.03, 1.12, 1.78          # panel width, bottom, height (inches)
GAP = (FW - 0.08 - 6 * PW) / 5
xs = [0.04 + k * (PW + GAP) for k in range(6)]
heads = ["One sky", "Rank it", "Slide a window", "Is it real?", "Weekly graphs", "Who moved?"]
notes = ["12 systems, power $\\div$ GHI,\nevery 15 minutes",
         "3 equal-frequency bins,\nrefitted in every window",
         "28 days long, a new\none every 7 days",
         "conditional TE vs 2,999\nday-shuffled copies, BH",
         "only edges that beat\nthe shuffles survive",
         "degree, strength, turnover\nvs normal for the weather"]


def card(k):
    x = xs[k]
    bg.add_patch(FancyBboxPatch((x, PY), PW, PH, boxstyle="round,pad=0,rounding_size=0.09",
                                fc=PALE, ec="none", zorder=0))
    cy = PY + PH - 0.15
    bg.add_patch(Circle((x + 0.15, cy), 0.085, fc=DEEP, ec="none", zorder=3))
    bg.text(x + 0.15, cy - 0.005, str(k + 1), ha="center", va="center", color="white", fontsize=7.2, zorder=4, **BOLD)
    bg.text(x + 0.28, cy, heads[k], ha="left", va="center", color=DEEP, fontsize=7.6, **BOLD)
    bg.text(x + PW / 2, PY - 0.06, notes[k], ha="center", va="top", color=INK, fontsize=6.4, linespacing=1.15)


def inset(k, pad=(0.1, 0.1, 0.1, 0.34)):
    l, b, r, t = pad
    x = xs[k]
    return fig.add_axes([(x + l) / FW, (PY + b) / FH, (PW - l - r) / FW, (PH - b - t) / FH])


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.patch.set_alpha(0)


for k in range(6):
    card(k)

# 1. one sky: power / GHI on one clear day, site 8 in coral, plus a sun
ax = inset(0, pad=(0.1, 0.12, 0.1, 0.34))
for n in nodes:
    y = d[n].rolling(2, min_periods=1).mean()
    ax.plot(d.index, y, color=CORAL if n == "M4_A" else GREEN, lw=1.1 if n == "M4_A" else 0.6,
            alpha=1 if n == "M4_A" else 0.55, zorder=3 if n == "M4_A" else 2)
clean(ax)
lo, hi_ = np.nanmin(d[nodes].to_numpy()), np.nanmax(d[nodes].to_numpy())
ax.set_ylim(lo, hi_ + 0.45 * (hi_ - lo))
ax.add_patch(Circle((0.5, 0.9), 0.07, transform=ax.transAxes, fc=GOLD, ec="none", clip_on=False))
for a in np.linspace(0, 2 * np.pi, 9)[:-1]:
    ax.plot([0.5 + 0.1 * np.cos(a), 0.5 + 0.14 * np.cos(a)], [0.9 + 0.1 * np.sin(a), 0.9 + 0.14 * np.sin(a)],
            transform=ax.transAxes, color=GOLD, lw=0.7, solid_capstyle="round", clip_on=False)
ax.text(0.98, 0.03, "site 8", transform=ax.transAxes, color=CORAL, fontsize=6.0, style="italic", ha="right")

# 2. rank bins: one system's day coloured by bin; a 30% loss keeps every bar in its bin
ax = inset(1, pad=(0.1, 0.4, 0.1, 0.34))
y = d["M4_A"].to_numpy()
q1, q2 = np.nanquantile(y, [1 / 3, 2 / 3])
cols = np.where(y <= q1, "white", np.where(y <= q2, MOSS, GREEN))
xx = np.arange(len(y))
ax.bar(xx, y, width=0.8, color=cols, edgecolor=GREEN, linewidth=0.25)
clean(ax)
ax.set_ylim(np.nanmin(y) * 0.85, np.nanmax(y) * 1.05)
for k_, (c_, lab) in enumerate([("white", "low"), (MOSS, "mid"), (GREEN, "high")]):
    ax.add_patch(Rectangle((0.05 + 0.31 * k_, -0.16), 0.07, 0.07, transform=ax.transAxes, fc=c_, ec=GREEN, lw=0.3, clip_on=False))
    ax.text(0.14 + 0.31 * k_, -0.125, lab, transform=ax.transAxes, fontsize=5.6, color=INK, va="center", clip_on=False)
bg.text(xs[1] + PW / 2, PY + 0.07, r"$\times$0.7 gives the same bins", ha="center", color=CORAL, fontsize=6.2, style="italic")

# 3. sliding windows: overlapping 28-day bars on a calendar strip
ax = inset(2, pad=(0.12, 0.2, 0.1, 0.36))
starts = pd.date_range("2020-03-02", periods=6, freq="7D")
for m, s in enumerate(starts):
    ax.add_patch(Rectangle((s, 5 - m), pd.Timedelta(days=28), 0.62, fc=DEEP if m == 5 else GREEN,
                           alpha=1 if m == 5 else 0.3 + 0.08 * m, lw=0))
ax.set_xlim(pd.Timestamp("2020-02-27"), pd.Timestamp("2020-05-12"))
ax.set_ylim(-0.6, 5.9)
clean(ax)
ax.axhline(-0.35, color=GREY, lw=0.5)
for mth in pd.date_range("2020-03-01", "2020-05-01", freq="MS"):
    ax.text(mth + pd.Timedelta(days=14), -0.55, f"{mth:%b}", fontsize=5.6, color=GREY, ha="center", va="top")
ax.annotate("", xy=(starts[5] + pd.Timedelta(days=31), 0.3), xytext=(starts[4] + pd.Timedelta(days=31), 1.3),
            arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.8, connectionstyle="arc3,rad=-0.3"))
ax.text(starts[5] + pd.Timedelta(days=30), 1.3, "+7 days", color=CORAL, fontsize=5.8, ha="left", va="center")

# 4. a real surrogate test for one edge
ax = inset(3, pad=(0.1, 0.3, 0.1, 0.42))
ax.hist(sur, bins=40, color=GREY, alpha=0.55, lw=0)
ax.axvline(obs[i_src, j_tgt], color=CORAL, lw=1.4)
clean(ax)
ax.set_xlim(sur.min() * 0.95, obs[i_src, j_tgt] * 1.12)
ax.text(0.02, 1.02, "2,999 shuffles", transform=ax.transAxes, color=GREY, fontsize=5.8, va="bottom")
ax.text(1.0, 1.02, "real", transform=ax.transAxes, color=CORAL, fontsize=5.8, va="bottom", ha="right")
ax.axhline(0, color=GREY, lw=0.4)
bg.text(xs[3] + PW / 2, PY + 0.16, f"site {SITES[nodes[i_src]]} $\\rightarrow$ site {SITES[nodes[j_tgt]]}",
        ha="center", color=INK, fontsize=6.0)
bg.text(xs[3] + PW / 2, PY + 0.05, "p = 1/3000", ha="center", color=CORAL, fontsize=6.0, style="italic")

# 5. three real networks, stacked like cards: summer, autumn, spring of 2019
ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 12, endpoint=False)
for m, kk in enumerate(pick):
    a5 = fig.add_axes([(xs[4] + 0.05 + 0.2 * m) / FW, (PY + 0.1 + 0.27 * (2 - m)) / FH, 0.58 / FW, 0.58 / FH])
    a5.set_xlim(-1.3, 1.3); a5.set_ylim(-1.3, 1.3); a5.set_aspect("equal"); a5.axis("off")
    a5.add_patch(FancyBboxPatch((-1.27, -1.27), 2.54, 2.54, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="white", ec=GREEN if m == 2 else "#C9D8CF", lw=0.6))
    px, py = 0.82 * np.cos(ang), 0.82 * np.sin(ang) - 0.12
    A = net["adj"][kk]
    for i in range(12):
        for j in range(12):
            if A[i, j]:
                a5.plot([px[i], px[j]], [py[i], py[j]], color=GREEN, lw=0.3, alpha=0.5)
    a5.scatter(px, py, s=4, c=[CORAL if n == "M4_A" else DEEP for n in nodes], zorder=3, lw=0)
    a5.text(-1.12, 1.12, f"{ends[kk]:%b}, {dens[kk]:.0%}", ha="left", va="top", fontsize=5.4, color=INK)

# 6. node scores in one window, threshold kappa = 2, one system above it -> local alarm
ax = inset(5, pad=(0.1, 0.22, 0.1, 0.4))
z = zsc[t_alarm]
hi = int(np.argmax(z))
ax.bar(range(12), z, color=[CORAL if i == hi else GREEN for i in range(12)], width=0.7, lw=0)
ax.axhline(2, color=DEEP, lw=0.7, ls=(0, (3, 1.5)))
ax.axhline(0, color=GREY, lw=0.4)
clean(ax)
ax.text(11.8, 2.12, r"$\kappa$", color=DEEP, fontsize=7, va="bottom", ha="right")
ax.text(hi, z[hi] + 0.15, "alarm", color=CORAL, fontsize=6.0, ha="center", va="bottom", style="italic")
ax.set_ylim(min(-1.5, z.min() - 0.2), max(3.2, z[hi] + 1.0))
bg.text(xs[5] + PW / 2, PY + 0.07, "one week, 12 systems", ha="center", color=GREY, fontsize=5.8)

# arrows between cards
for k in range(5):
    x0, x1 = xs[k] + PW + 0.005, xs[k + 1] - 0.005
    bg.add_patch(FancyArrowPatch((x0, PY + PH * 0.5), (x1, PY + PH * 0.5),
                                 arrowstyle="-|>,head_length=3,head_width=2", color=CORAL, lw=1.0, zorder=5))

# ---------------------------------------------------------------- evaluation band
BY, BH = 0.06, 0.4
x0, x1 = 0.62, FW - 0.04
t0, t1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2023-01-01")
tx = lambda t: x0 + (x1 - x0) * (pd.Timestamp(t) - t0) / (t1 - t0)
bg.text(0.06, BY + BH / 2, "Tested\nonce", ha="left", va="center", color=DEEP, fontsize=7.6, linespacing=1.05, **BOLD)
bg.add_patch(FancyBboxPatch((tx("2019-01-01"), BY), tx("2021-01-01") - tx("2019-01-01") - 0.03, BH,
                            boxstyle="round,pad=0,rounding_size=0.08", fc=PALE, ec="none"))
bg.add_patch(FancyBboxPatch((tx("2021-01-01") + 0.03, BY), tx("2023-01-01") - tx("2021-01-01") - 0.03, BH,
                            boxstyle="round,pad=0,rounding_size=0.08", fc=DEEP, ec="none"))
bg.text(tx("2019-01-01") + 0.1, BY + BH * 0.68, "Develop, 2019 to 2020", color=DEEP, fontsize=7.0, va="center", **BOLD)
bg.text(tx("2019-01-01") + 0.1, BY + BH * 0.3, "tune everything on 18 injected faults and 2 outages", color=INK, fontsize=6.2, va="center")
bg.text(tx("2021-01-01") + 0.22, BY + BH * 0.68, "Held out, 2021 to 2022", color="white", fontsize=7.0, va="center", **BOLD)
bg.text(tx("2021-01-01") + 0.22, BY + BH * 0.3, "one run, seven methods, 3 real faults", color="#C9D6D0", fontsize=6.2, va="center")
for t in ("2021-09-11", "2022-05-24", "2022-06-11"):
    bg.plot([tx(t)], [BY + BH + 0.06], marker="v", ms=3.4, color=CORAL, mec="none")
bg.text(tx("2022-07-20") + 0.08, BY + BH + 0.06, "real faults", color=CORAL, fontsize=6.0, va="center", style="italic")
# the lock
lx = tx("2021-01-01")
cy = BY + BH / 2
bg.add_patch(Circle((lx, cy), 0.12, fc=GOLD, ec="white", lw=1.2, zorder=5))
bg.add_patch(Rectangle((lx - 0.042, cy - 0.05), 0.084, 0.064, fc=DEEP, ec="none", zorder=6))
bg.add_patch(matplotlib.patches.Arc((lx, cy + 0.016), 0.056, 0.075, theta1=0, theta2=180, color=DEEP, lw=0.9, zorder=6))
bg.text(lx, BY + BH + 0.05, "settings locked (git tag v1.0-locked)", ha="center", color=DEEP, fontsize=6.0, style="italic")

out = HERE / "figures"
fig.savefig(out / "method_pipeline.pdf")
fig.savefig(out / "method_pipeline.png", dpi=300)
print("edge", SITES[nodes[i_src]], "->", SITES[nodes[j_tgt]], "obs", round(float(obs[i_src, j_tgt]), 4),
      "sur max", round(float(sur.max()), 4), "p", p_val, "| networks", [str(ends[k].date()) for k in pick],
      [round(float(dens[k]), 2) for k in pick], "| alarm window", sc["window_end"][t_alarm], "node", SITES[nodes[int(np.argmax(zsc[t_alarm]))]])
