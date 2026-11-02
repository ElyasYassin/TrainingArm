"""
draw_robustness_figure.py
=========================
What 150 reach draws say about every M1<->network correlation.

    A  the full distribution of r for all 20 metric x model cells, v1 against
       v2 on identical trials — the spread is the point
    B  robustness (% of draws positive) against detectability (% reaching
       p<0.05 at n=8), which are different things and are usually confused
    C  the three cells that became robustly positive under v2, as distributions

Reads draw_robustness.json; recomputes nothing.

Outputs (figures_mouse_ephys/):
    report_draw_robustness.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python draw_robustness_figure.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))

D = json.load(open(HERE / "draw_robustness.json"))
R = D["results"]
RC = D["r_crit"]
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
MODELS = ["RNN", "GRUlin", "pureRNN", "MLP"]
C1, C2 = "#9aa5a0", "#1f6f72"
HILITE = [("R2_skew", "pureRNN"), ("R2_skew", "GRUlin"), ("Circulation", "GRUlin")]

fig = plt.figure(figsize=(16.5, 6.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.05], wspace=.3)

# ── A: every cell, v1 vs v2 ────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
cells = [(m, s) for m in METRICS for s in MODELS]
y = np.arange(len(cells))
for i, (m, s) in enumerate(cells):
    for gen, col, off in (("v1", C1, -.19), ("v2", C2, +.19)):
        k = f"{m}|{s}|{gen}"
        if k not in R:
            continue
        r = R[k]
        ax.plot([r["p5"], r["p95"]], [i + off] * 2, "-", color=col, lw=2.4,
                solid_capstyle="round", alpha=.85)
        ax.scatter([r["median"]], [i + off], s=34, color=col, zorder=4,
                   edgecolor="white", linewidth=.7)
    if (m, s) in HILITE:
        ax.axhspan(i - .45, i + .45, color="#fdf0d5", zorder=0)
ax.axvline(0, color="#444", lw=1)
for v in (-RC, RC):
    ax.axvline(v, color="#a63329", lw=1, ls="--", alpha=.7)
ax.text(RC, len(cells) - .2, " p<0.05\n at n=8", fontsize=8, color="#a63329",
        va="top")
ax.set_yticks(y)
ax.set_yticklabels([f"{m} · {s}" for m, s in cells], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(-1, 1)
ax.set_xlabel("Pearson r, M1 vs network")
ax.set_title("A  Every correlation, 5th–95th percentile over 150 reach draws\n"
             "grey = v1 networks, teal = v2 (full-sequence training), "
             "identical trials", fontsize=11, loc="left")
ax.grid(alpha=.25, axis="x")

# ── B: robustness vs detectability ─────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
for gen, col, mk in (("v1", C1, "o"), ("v2", C2, "o")):
    xs = [R[f"{m}|{s}|{gen}"]["pct_positive"] for m in METRICS for s in MODELS
          if f"{m}|{s}|{gen}" in R]
    ys = [R[f"{m}|{s}|{gen}"]["pct_sig"] for m in METRICS for s in MODELS
          if f"{m}|{s}|{gen}" in R]
    ax.scatter(xs, ys, s=52, color=col, marker=mk, alpha=.85,
               edgecolor="white", linewidth=.8, label=gen, zorder=3)
for m, s in HILITE:
    r = R[f"{m}|{s}|v2"]
    ax.annotate(f"{m}\n{s}", (r["pct_positive"], r["pct_sig"]),
                textcoords="offset points", xytext=(-8, 6), ha="right",
                fontsize=8, color=C2, fontweight="bold")
ax.axvline(50, color="#888", lw=.9, ls=":")
ax.set_xlabel("% of draws with r > 0   (robustness)")
ax.set_ylabel("% of draws reaching p<0.05   (detectability)")
ax.set_title("B  These are not the same thing\n"
             "a cell can be 100% positive and rarely significant",
             fontsize=11, loc="left")
ax.legend(fontsize=9, frameon=False, title="networks")
ax.grid(alpha=.25)
ax.set_xlim(-3, 103); ax.set_ylim(-2, 40)

# ── C: the three cells that moved ──────────────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
pos = np.arange(len(HILITE))
for j, (m, s) in enumerate(HILITE):
    for gen, col, off in (("v1", C1, -.17), ("v2", C2, +.17)):
        r = R[f"{m}|{s}|{gen}"]
        ax.plot([j + off] * 2, [r["p5"], r["p95"]], "-", color=col, lw=7,
                solid_capstyle="round", alpha=.55)
        ax.scatter([j + off], [r["median"]], s=64, color=col, zorder=4,
                   edgecolor="white", linewidth=1)
        ax.annotate(f"{r['pct_positive']:.0f}%", (j + off, r["p95"]),
                    textcoords="offset points", xytext=(0, 6), ha="center",
                    fontsize=8.5, color=col, fontweight="bold")
ax.axhline(0, color="#444", lw=1)
ax.axhline(RC, color="#a63329", lw=1, ls="--", alpha=.7)
ax.text(len(HILITE) - .5, RC, " p<0.05", fontsize=8.5, color="#a63329", va="bottom",
        ha="right")
ax.set_xticks(pos)
ax.set_xticklabels([f"{m}\n{s}" for m, s in HILITE], fontsize=9)
ax.set_ylim(-.8, 1.0)
ax.set_ylabel("Pearson r")
ax.set_title("C  The three cells that became robust under v2\n"
             "% = draws with r > 0; bar = 5th–95th percentile",
             fontsize=11, loc="left")
ax.grid(alpha=.25, axis="y")

fig.suptitle("How much does the M1–network correlation depend on which reaches "
             "you use, and on how the network was trained?",
             fontsize=13.5, y=1.02)
for ext in ("png", "svg"):
    p = OUT / f"report_draw_robustness.{ext}"
    fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print(f"\ncells robustly positive under v2 (>=95% of draws):")
for m in METRICS:
    for s in MODELS:
        r = R.get(f"{m}|{s}|v2")
        if r and r["pct_positive"] >= 95:
            v1 = R[f"{m}|{s}|v1"]
            print(f"  {m:13s}{s:9s} v2 median {r['median']:+.2f} "
                  f"[{r['p5']:+.2f},{r['p95']:+.2f}] {r['pct_positive']:.0f}% pos, "
                  f"{r['pct_sig']:.0f}% sig   (v1 was {v1['median']:+.2f}, "
                  f"{v1['pct_positive']:.0f}% pos)")
