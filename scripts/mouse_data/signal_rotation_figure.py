"""
signal_rotation_figure.py
=========================
Where the five populations sit, once M1, the two policies, the muscle output and
the sensory feedback are all measured on the same window and the same reaches.

    A  tangling, per mouse, across the five populations (log, paired)
    B  the four rotation metrics, per mouse, five populations
    C  the feedback construction control -- what happens when you stop stacking
       joint angles with their own derivatives

Reads report_summary_signals.json and feedback_construction.json; recomputes
nothing.

Outputs (figures_mouse_ephys/):
    report_signal_rotation.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python signal_rotation_figure.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

SYS = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP"),
       ("muscle", "Muscle"), ("feedback", "Feedback")]
# neural / internal vs periphery -- the grouping the figure is testing
COL = {"m1_new": "#444444", "rnn": "#1f77b4", "mlp": "#ff7f0e",
       "muscle": "#8c564b", "feedback": "#2ca02c"}
MICE = ["49", "56", "58", "59", "97", "159", "164", "271"]
MCOL = {m: plt.cm.tab10(i % 10) for i, m in enumerate(MICE)}
ROT = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
       ("r2_skew", "R²_skew"), ("circ", "Circulation")]

rows = json.load(open(HERE / "report_summary_signals.json"))["per_mouse"]["keep"]
FC = json.load(open(HERE / "feedback_construction.json"))

fig = plt.figure(figsize=(16.5, 8.4))
gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 2.0, 1.05], height_ratios=[1, 1],
                      wspace=.3, hspace=.45)

# ── A: tangling ─────────────────────────────────────────────────────────────
ax = fig.add_subplot(gs[:, 0])
xs = np.arange(len(SYS))
for r in rows:
    y = [r["vals"]["tangling"][s] for s, _ in SYS]
    ax.plot(xs, y, "-", color=MCOL[r["mouse"]], lw=1.3, alpha=.75, zorder=2)
    ax.scatter(xs, y, s=26, color=MCOL[r["mouse"]], zorder=3,
               edgecolor="white", linewidth=.5)
med = [st.median([r["vals"]["tangling"][s] for r in rows]) for s, _ in SYS]
ax.plot(xs, med, "-", color="black", lw=2.6, zorder=4, label="median")
ax.set_yscale("log")
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in SYS], fontsize=9.5)
ax.set_ylabel("Tangling (log)")
ax.set_title("A  Tangling across the five populations\n"
             "one line per mouse; lower = cleaner flow", fontsize=11, loc="left")
ax.grid(alpha=.3, axis="y")
ax.legend(fontsize=8.5, frameon=False)
for i, (s, lab) in enumerate(SYS):
    ax.annotate(f"{med[i]:,.0f}", (i, med[i]), textcoords="offset points",
                xytext=(0, -16), ha="center", fontsize=7.5, color="black")

# ── B: the four rotation metrics ────────────────────────────────────────────
for k, (mk, lab) in enumerate(ROT):
    ax = fig.add_subplot(gs[k // 2, 1 + 0]) if False else fig.add_subplot(
        gs[k // 2, 1].subgridspec(1, 2, wspace=.34)[0, k % 2])
    for r in rows:
        y = [r["vals"][mk][s] for s, _ in SYS]
        ax.plot(xs, y, "-", color=MCOL[r["mouse"]], lw=1.0, alpha=.6, zorder=2)
        ax.scatter(xs, y, s=20, color=MCOL[r["mouse"]], zorder=3,
                   edgecolor="white", linewidth=.4)
    m = [st.median([r["vals"][mk][s] for r in rows]) for s, _ in SYS]
    ax.plot(xs, m, "-", color="black", lw=2.2, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in SYS], fontsize=7.5, rotation=32, ha="right")
    ax.set_title(lab, fontsize=10, loc="left")
    ax.grid(alpha=.3, axis="y")
    if mk == "circ":
        ax.annotate("phase-plane\nartifact →", (4, m[4]), textcoords="offset points",
                    xytext=(-14, -4), ha="right", va="center", fontsize=7.5,
                    color="#a63329", fontweight="bold")
fig.text(.395, .955, "B  The four rotation metrics — higher = more rotational",
         fontsize=11, ha="left", fontweight="bold")

# ── C: feedback construction ────────────────────────────────────────────────
ax = fig.add_subplot(gs[:, 2])
labs = ["Complex-eig", "Antisymmetry", "R²_skew", "Circulation"]
keys = ["eigscore", "antisym", "r2_skew", "circ"]
w, ypos = .26, np.arange(len(keys))
for i, (b, col, hatch) in enumerate((("angles", "#9aa5a0", None),
                                     ("speeds", "#c7cfd9", None),
                                     ("both", "#a63329", None))):
    v = [FC["median"][b][k] for k in keys]
    ax.barh(ypos + (i - 1) * w, v, height=w, color=col, hatch=hatch,
            edgecolor="white", linewidth=.6,
            label={"angles": "joint angles only (6)",
                   "speeds": "joint speeds only (6)",
                   "both": "stacked together (12)"}[b])
ax.set_yticks(ypos); ax.set_yticklabels(labs, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("median over the 8 mice")
ax.set_title("C  The feedback population is not\nrotational — its construction is",
             fontsize=11, loc="left")
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.grid(alpha=.3, axis="x")
ax.annotate(f"{FC['median']['both']['circ'] / FC['median']['speeds']['circ']:.1f}×"
            " the larger half",
            (FC["median"]["both"]["circ"], 3 - w), textcoords="offset points",
            xytext=(-6, 0), ha="right", va="center", fontsize=8,
            color="white", fontweight="bold")

fig.suptitle("Rotation across M1, the trained policies, muscle output and sensory "
             "feedback — model window, good reaches", fontsize=13.5, y=1.0)
for ext in ("png", "svg"):
    p = OUT / f"report_signal_rotation.{ext}"
    fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print("\nmedian by population, good reaches:")
print(f"  {'metric':14s}" + "".join(f"{l:>12}" for _, l in SYS))
for mk, lab in [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
                ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
                ("circ", "Circulation")]:
    f = ",.0f" if mk == "tangling" else ".3f"
    print(f"  {lab:14s}" + "".join(
        f"{st.median([r['vals'][mk][s] for r in rows]):>12{f}}" for s, _ in SYS))
