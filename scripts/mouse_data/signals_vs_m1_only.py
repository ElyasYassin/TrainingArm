"""
signals_vs_m1_only.py
=====================
Raw signals against M1, networks left out.

x = sensory input (joint angles + speeds) or muscle activity; y = M1.
Rows: Tangling, Circulation, R2_skew. Two views side by side:

  per-mouse -- one point per mouse, metric averaged over the 25 reach subsets
               (granularity_full.pkl), n = 8
  chunks3   -- one point per 3-reach block (chunks3_points.pkl), n = 69,
               coloured by mouse. M271 supplies 30 of the 69 blocks, so the
               title also gives r_within: Pearson on mouse-demeaned values.

Tangling is plotted and correlated on log10 (it spans orders of magnitude).

Outputs: figures_mouse_ephys/report_signals_vs_m1_only.png / .svg
Run: cd scripts/mouse_data && python signals_vs_m1_only.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

OUTD = Path("figures_mouse_ephys"); OUTD.mkdir(exist_ok=True)
METRICS = [("tangling", "Tangling", True), ("circ", "Circulation", False),
           ("r2_skew", "R2_skew", False)]
SIGS = [("feedback", "sensory input (joint angles + speeds)", "#4fa3d1"),
        ("muscle", "muscle activity", "#d1660d")]
GREY = "#6b737d"

draws = pickle.load(open("granularity_full.pkl", "rb"))["per-mouse"]["draws"]
ms = sorted({m for d in draws for m in d}, key=int)
avg = {m: {s: {mk: float(np.nanmean([d[m][s][mk] for d in draws if m in d]))
               for mk, _, _ in METRICS} for s in ("m1", "feedback", "muscle")}
       for m in ms}
blocks = pickle.load(open("chunks3_points.pkl", "rb"))
bm = np.array([b["mouse"] for b in blocks])
cmap = plt.get_cmap("tab10")
mcol = {m: cmap([0, 1, 2, 3, 4, 5, 6, 9][i]) for i, m in enumerate(ms)}  # skip grey


def tf(v, log):
    v = np.asarray(v, float)
    return np.log10(v) if log else v


def style(ax):
    ax.grid(alpha=.2); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7)


def fit_line(ax, x, y, c):
    b1, b0 = np.polyfit(x, y, 1)
    xr = np.linspace(x.min(), x.max(), 40)
    ax.plot(xr, b1 * xr + b0, "-", color=c, lw=1.6, zorder=2)


fig, axs = plt.subplots(3, 4, figsize=(15, 10.5), squeeze=False)
summary = []
for i, (mk, mlab, log) in enumerate(METRICS):
    for j, (sk, slab, col) in enumerate(SIGS):
        # per-mouse view
        ax = axs[i][j]
        x = tf([avg[m][sk][mk] for m in ms], log)
        y = tf([avg[m]["m1"][mk] for m in ms], log)
        r, p = pearsonr(x, y); rho, prho = spearmanr(x, y)
        c = col if p < 0.05 else "#9aa2ab"
        ax.scatter(x, y, s=46, color=c, edgecolor="white", lw=.5, zorder=3)
        for xi, yi, m in zip(x, y, ms):
            ax.annotate(f"M{m}", (xi, yi), fontsize=6.6, color=GREY,
                        xytext=(3.5, 3.5), textcoords="offset points")
        fit_line(ax, x, y, c)
        ax.set_title(f"r={r:+.2f} p={p:.3f}   ρ={rho:+.2f} p={prho:.3f}",
                     fontsize=8.5, loc="left", color=c if p < .05 else GREY)
        summary.append((mlab, sk, "per-mouse", 8, r, p, rho, prho, None, None))
        # chunks3 view
        ax2 = axs[i][2 + j]
        x = tf([b["vals"][sk][mk] for b in blocks], log)
        y = tf([b["vals"]["m1"][mk] for b in blocks], log)
        r, p = pearsonr(x, y); rho, prho = spearmanr(x, y)
        xd, yd = x.copy(), y.copy()
        for m in ms:
            k = bm == m
            xd[k] -= x[k].mean(); yd[k] -= y[k].mean()
        rw, pw = pearsonr(xd, yd)
        c = col if p < 0.05 else "#9aa2ab"
        for m in ms:
            k = bm == m
            ax2.scatter(x[k], y[k], s=20, color=mcol[m], alpha=.8,
                        edgecolor="white", lw=.3, zorder=3, label=f"M{m}")
        fit_line(ax2, x, y, c)
        ax2.set_title(f"r={r:+.2f} p={p:.3f}   ρ={rho:+.2f}\n"
                      f"within-mouse r={rw:+.2f} p={pw:.3f}",
                      fontsize=8.5, loc="left", color=c if p < .05 else GREY)
        summary.append((mlab, sk, "chunks3", len(x), r, p, rho, prho, rw, pw))
        for a in (ax, ax2):
            style(a)
            if i == 2:
                a.set_xlabel(("log10 " if log else "") + slab, fontsize=8)
    axs[i][0].set_ylabel(("log10 " if log else "") + f"M1 {mlab}", fontsize=10)
    axs[i][2].set_ylabel(("log10 " if log else "") + f"M1 {mlab}", fontsize=10)

heads = ["sensory input\nper mouse (n=8)", "muscle activity\nper mouse (n=8)",
         "sensory input\n3-reach blocks (n=69)", "muscle activity\n3-reach blocks (n=69)"]
for j, h in enumerate(heads):
    axs[0][j].annotate(h, (0.5, 1.3), xycoords="axes fraction", ha="center",
                       fontsize=10, fontweight="bold")
h, l = axs[0][2].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(ms), fontsize=8, frameon=False,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Sensory input and muscle activity against M1 "
             "(model window, v2 reach filter)\nline + title coloured = Pearson p<0.05 "
             "(uncorrected); grey = not significant", fontsize=12.5, y=1.02)
fig.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ("png", "svg"):
    fig.savefig(OUTD / f"report_signals_vs_m1_only.{ext}",
                dpi=155 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved report_signals_vs_m1_only.{ext}")

print(f"\n{'metric':12s} {'signal':9s} {'view':10s} {'n':>3s} {'r':>6s} {'p':>6s}"
      f" {'rho':>6s} {'p':>6s} {'r_wm':>6s} {'p':>6s}")
for mlab, sk, v, n, r, p, rho, prho, rw, pw in summary:
    w = f"{rw:+6.2f} {pw:6.3f}" if rw is not None else ""
    print(f"{mlab:12s} {sk:9s} {v:10s} {n:3d} {r:+6.2f} {p:6.3f} {rho:+6.2f} {prho:6.3f} {w}")
