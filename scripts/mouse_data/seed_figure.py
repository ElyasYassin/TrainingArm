"""
seed_figure.py
==============
The across-network result: 20 independently trained networks per architecture,
each giving one correlation with M1, tested against zero.

    A  R2_skew — every seed's median r, by architecture, with the mean and its
       confidence interval. The sampling unit is the trained network.
    B  the same for Tangling and Antisymmetry, the other two metrics where the
       across-seed test is significant
    C  mean r by architecture and metric, with significance marked — the whole
       result in one panel

Reads seed_correlation.json; recomputes nothing.

Outputs (figures_mouse_ephys/):
    report_seed_correlation.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python seed_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

D = json.load(open(HERE / "seed_correlation.json"))
R, T = D["results"], D["results"]["_across_seed_tests"]
ARCH = [("RNN", "GRU + MLP head", "#1f77b4"),
        ("GRUlin", "GRU + linear", "#4fa3d1"),
        ("pureRNN", "vanilla RNN", "#8c6bb1"),
        ("MLP", "feedforward", "#d1660d")]
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]

fig = plt.figure(figsize=(16.4, 5.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.15], wspace=.28)


def swarm(ax, metric, title, note=None):
    for i, (lab, sub, col) in enumerate(ARCH):
        meds = np.array(R[f"{metric}|{lab}"]["medians"], float)
        meds = meds[np.isfinite(meds)]
        x = i + np.linspace(-.16, .16, len(meds))
        ax.scatter(x, meds, s=26, color=col, alpha=.75, zorder=3,
                   edgecolor="white", linewidth=.4)
        t = T[f"{metric}|{lab}"]
        m, sd, n = t["mean"], t["sd"], t["n"]
        ci = 1.96 * sd / np.sqrt(n)
        ax.plot([i - .28, i + .28], [m, m], "-", color=col, lw=3, zorder=5)
        ax.plot([i, i], [m - ci, m + ci], "-", color=col, lw=1.8, zorder=4)
        star = "***" if t["p"] < .001 else ("**" if t["p"] < .01
                                            else ("*" if t["p"] < .05 else "n.s."))
        ax.annotate(star, (i, max(meds.max(), m + ci)), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=10.5, color=col,
                    fontweight="bold")
    ax.axhline(0, color="#444", lw=1.1)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for l, _, _ in ARCH], fontsize=9.5)
    ax.set_ylabel("median r vs M1, per network")
    ax.set_title(title, fontsize=11.5, loc="left")
    ax.grid(alpha=.25, axis="y")
    if note:
        ax.text(.02, .02, note, transform=ax.transAxes, fontsize=8.5,
                color="#5a646e", va="bottom")


ax = fig.add_subplot(gs[0, 0])
swarm(ax, "R2_skew", "A  R²_skew — each dot is one trained network\n"
                     "bar = mean over 20 seeds, whisker = 95% CI",
      "recurrent > feedforward")

ax = fig.add_subplot(gs[0, 1])
swarm(ax, "Tangling", "B  Tangling — same 20 networks\n"
                      "the feedforward model shows nothing")

# ---- C: the whole result ---------------------------------------------------
ax = fig.add_subplot(gs[0, 2])
w = 0.2
ypos = np.arange(len(METRICS))
for i, (lab, _, col) in enumerate(ARCH):
    means = [T[f"{m}|{lab}"]["mean"] for m in METRICS]
    ps = [T[f"{m}|{lab}"]["p"] for m in METRICS]
    off = (i - 1.5) * w
    ax.barh(ypos + off, means, height=w, color=col, edgecolor="white",
            linewidth=.6, label=lab)
    for y, mval, p in zip(ypos + off, means, ps):
        if p < 0.05:
            ax.annotate("*", (mval, y), textcoords="offset points",
                        xytext=(4 if mval > 0 else -8, -3.5), fontsize=11,
                        color=col, fontweight="bold")
ax.axvline(0, color="#444", lw=1.1)
ax.set_yticks(ypos)
ax.set_yticklabels(METRICS, fontsize=9.5)
ax.invert_yaxis()
ax.set_xlabel("mean r vs M1 over 20 networks")
ax.set_title("C  Every metric and architecture\n* = p < 0.05 against zero",
             fontsize=11.5, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="lower right")
ax.grid(alpha=.25, axis="x")

fig.suptitle("Across 20 independently trained networks: does the average network "
             "correlate with M1?  (8 mice held fixed)", fontsize=13.5, y=1.02)
for ext in ("png", "svg"):
    p = OUT / f"report_seed_correlation.{ext}"
    fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print("\nacross-seed means (p against zero):")
for m in METRICS:
    print(f"  {m:14s}" + "".join(
        f"{lab} {T[f'{m}|{lab}']['mean']:+.2f}"
        f"{'*' if T[f'{m}|{lab}']['p'] < .05 else ' '}  " for lab, _, _ in ARCH))
