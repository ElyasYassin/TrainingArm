"""
signal_vs_m1_scatter.py
=======================
The raw signals plotted against M1 directly.

x = the proprioceptive INPUT (joint angles + speeds) or the muscle-activation
OUTPUT; y = M1. One row per rotation metric. The networks are shown in the
remaining columns on the same axes, so "does the network exceed the signals it
maps between?" can be read off the clouds rather than taken from a summary r.

Per-mouse view: one point per mouse, metric averaged over the 25 reach subsets,
so 8 points. Mice are labelled because two of them are not measured like the
others -- M159 has only 3 keep reaches (fit with nj=2 rather than nj=4) and
M164 has 7.

For networks the plotted seed is the one whose r is nearest the median of the
20, so the cloud is representative rather than best-case.

Outputs: figures_mouse_ephys/report_signal_vs_m1_permouse.png / .svg
Run: cd scripts/mouse_data && python signal_vs_m1_scatter.py
"""
from __future__ import annotations
import json, pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

OUTD = Path("figures_mouse_ephys"); OUTD.mkdir(exist_ok=True)
SEEDS = json.load(open("arch_seeds.json"))["seeds"]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
COLS = [("feedback", "sensory input\n(joint angles + speeds)", "#6f7883"),
        ("muscle", "muscle activity\n(model output)", "#aab1b9"),
        ("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
NET = {"gru_linear", "pure_rnn", "mlp"}
GREY = "#9aa2ab"

draws = pickle.load(open("granularity_full.pkl", "rb"))["per-mouse"]["draws"]
ms = sorted({m for d in draws for m in d}, key=int)
avg = {m: {s: {mk: float(np.nanmean([d[m][s][mk] for d in draws if m in d]))
               for mk, _ in METRICS} for s in draws[0][m]} for m in ms}
SMALL = {"159", "164"}

fig, axs = plt.subplots(len(METRICS), len(COLS),
                        figsize=(3.35 * len(COLS), 3.15 * len(METRICS)),
                        squeeze=False)
for i, (mk, mlab) in enumerate(METRICS):
    y = np.array([avg[m]["m1"][mk] for m in ms])
    for j, (key, lab, col) in enumerate(COLS):
        ax = axs[i][j]
        if key in NET:
            rs = {}
            for s in SEEDS:
                k = f"{key}|{s}"
                x = np.array([avg[m][k][mk] for m in ms])
                g = np.isfinite(x) & np.isfinite(y)
                if g.sum() >= 4 and np.ptp(x[g]) > 0:
                    rs[s] = pearsonr(x[g], y[g])[0]
            pick = min(rs, key=lambda s: abs(rs[s] - np.median(list(rs.values()))))
            x = np.array([avg[m][f"{key}|{pick}"][mk] for m in ms])
            sub = f"seed {pick} (median of 20)"
        else:
            x = np.array([avg[m][key][mk] for m in ms])
            sub = "single series"
        g = np.isfinite(x) & np.isfinite(y)
        r, p = pearsonr(x[g], y[g])
        c = col if p < 0.05 else GREY
        for xi, yi, m in zip(x, y, ms):
            small = m in SMALL
            ax.scatter([xi], [yi], s=64 if small else 46,
                       marker="^" if small else "o",
                       color=c, alpha=.9, zorder=3,
                       edgecolor="#b3271e" if small else "white",
                       linewidth=1.4 if small else .5)
            ax.annotate(f"M{m}", (xi, yi), fontsize=6.6,
                        color="#b3271e" if small else "#6b737d",
                        xytext=(3.5, 3.5), textcoords="offset points")
        if np.ptp(x[g]) > 0:
            b1, b0 = np.polyfit(x[g], y[g], 1)
            xr = np.linspace(x[g].min(), x[g].max(), 40)
            ax.plot(xr, b1 * xr + b0, "-", color=c, lw=1.8, zorder=2)
        ax.set_title(f"r = {r:+.2f}   p = {p:.3f}", fontsize=9, loc="left",
                     color=c if p < 0.05 else "#6b737d")
        ax.grid(alpha=.2); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.set_ylabel(f"M1 {mlab}", fontsize=10)
        if i == 0:
            ax.annotate(lab, (0.5, 1.28), xycoords="axes fraction",
                        ha="center", fontsize=10, fontweight="bold")
        if i == len(METRICS) - 1:
            ax.set_xlabel(sub, fontsize=7.5, color="#6b737d")
fig.suptitle("Raw signals and network hidden states against M1\n"
             "one point per mouse (metric averaged over 25 reach subsets); "
             "red triangles = M159 (3 reaches, nj=2) and M164 (7 reaches)",
             fontsize=12.5, y=1.035)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(OUTD / f"report_signal_vs_m1_permouse.{ext}",
                dpi=155 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved report_signal_vs_m1_permouse.{ext}")
