"""
granularity_strip_figure.py
===========================
All sampling schemes side by side, in one strip -- the corrected replacement for
report_metric_effect_sizes_granularity.png.

The original strip (seed_granularity_figure.py) was wrong in its two coarsest
columns. It passed a whole mouse's reaches to analyse_data, which then ran
_select_best internally and picked a best-8 SEPARATELY for M1 and for every
network, so the two sides were measured on different trials. rotation_metrics
N_BEST is 8, so any group larger than that triggers it: per-mouse (up to 90
reaches) and chunks10 were both affected; chunks5 and chunks3 were not.

Everything here reads granularity_full.json, where every scheme passes at most 8
reaches, identical for M1, the signals and each network. The per-mouse column
reproduces seed_correlation.json exactly, which is the check that the matching
is right.

Outputs:
    figures_mouse_ephys/report_granularity_strip.png / .svg

Run:  cd scripts/mouse_data && python granularity_strip_figure.py
      (base env is fine -- reads JSON, no torch)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
G = json.load(open(HERE / "granularity_full.json"))

SCHEMES = ["extremes", "per-mouse", "chunks8", "chunks5"]
METRICS = ["R2_skew", "Tangling", "Circulation"]
ARCH = [("GRU + linear", "#4fa3d1"), ("vanilla RNN", "#8c6bb1"),
        ("feedforward", "#d1660d")]
GREY = "#9aa2ab"
ALPHA = 0.05
ROW, GAP = 1.0, 1.0

fig, axs = plt.subplots(1, len(SCHEMES), figsize=(19.0, 5.6), squeeze=False)
lo = hi = 0.0

for j, scheme in enumerate(SCHEMES):
    ax = axs[0][j]
    res = G[scheme]
    ticks, labels, seps, y = [], [], [], 0.0
    for mlab in METRICS:
        ys = []
        for lab, col in ARCH:
            rec = res.get(f"{mlab}|{lab}")
            if rec is None:
                ys.append(y); y += ROW; continue
            m, a, b = rec["mean"], rec["lo"], rec["hi"]
            sg = rec["p"] < ALPHA
            c = col if sg else GREY
            lo, hi = min(lo, a), max(hi, b)
            ax.plot([a, b], [y, y], "-", color=c, lw=2.0, alpha=.85,
                    zorder=3, solid_capstyle="butt")
            for e in (a, b):
                ax.plot([e, e], [y - .17, y + .17], "-", color=c, lw=1.4)
            ax.scatter([m], [y], s=54, zorder=5,
                       facecolor=c if sg else "white", edgecolor=c, linewidth=1.6)
            tip = b if m >= 0 else a
            ax.annotate(f"{m:+.2f}", (tip + (0.02 if m >= 0 else -0.02), y),
                        ha="left" if m >= 0 else "right", va="center",
                        fontsize=8.0, color=c,
                        fontweight="bold" if sg else "normal")
            ys.append(y); y += ROW
        ticks.append(float(np.mean(ys))); labels.append(mlab)
        seps.append(y + GAP / 2 - ROW / 2); y += GAP
    seps.pop()
    for s in seps:
        ax.axhline(s, color="#dfe3e8", lw=1.0, zorder=0)
    ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels if j == 0 else [""] * len(ticks),
                       fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.invert_yaxis()
    ax.grid(alpha=.22, axis="x")
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    warn = "\n(mice picked by M1 value - |r| inflated)" if scheme == "extremes" else ""
    ax.set_title(f"{scheme}\n{res['_n_points']} points{warn}",
                 fontsize=10.5, loc="left",
                 color="#a1425a" if scheme == "extremes" else "#1b1f24")
    ax.set_xlabel("mean r vs M1 across 20 networks", fontsize=9.5)

for ax in axs[0]:
    ax.set_xlim(lo - 0.12, hi + 0.16)

handles = [Line2D([], [], marker="o", ls="none", ms=8, color=c,
                  markeredgecolor=c, label=l) for l, c in ARCH]
handles += [Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="white",
                   color=GREY, markeredgecolor=GREY, label="not significant")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
           ncol=4, frameon=False, fontsize=10)
fig.text(0.5, -0.155,
         "coarse to fine, same 8 mice and same v2 keep reaches throughout.  "
         "every scheme passes at most 8 reaches, identical for M1 and every "
         "network - no per-system selection.",
         ha="center", fontsize=9, color="#5a646e")
fig.suptitle("Does the M1 correlation survive finer sampling?", fontsize=14, y=1.04)

for ext in ("png", "svg"):
    p = OUTD / f"report_granularity_strip.{ext}"
    fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print(f"\n{'='*70}\nR2_skew across schemes\n{'='*70}")
print(f"  {'scheme':12s}" + "".join(f"{l:>16}" for l, _ in ARCH))
for scheme in SCHEMES:
    row = f"  {scheme:12s}"
    for lab, _ in ARCH:
        rec = G[scheme].get(f"R2_skew|{lab}")
        row += f"{rec['mean']:+16.3f}" if rec else f"{'-':>16}"
    print(row)
