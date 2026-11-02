"""
resemblance_figure.py
=====================
Paper figure for "does the RNN or MLP resemble M1 more, in LEVEL", produced for
BOTH M1 variants so the alignment fix is visible:
  * paper_resemblance_levels_m1_old.png  -- OLD .mat M1 (reachMax-centred artifact)
  * paper_resemblance_levels_m1_new.png  -- corrected reach-windowed M1 (the fix)

One panel per rotation metric. Each panel plots the metric LEVEL for M1 / RNN / MLP
as mean +/- SEM bars with per-mouse dots and faint paired connectors (each mouse
contributes one dot to all three). The panel title states which architecture is
closer to M1 (count out of n) and the paired Wilcoxon p. Scale-mismatched metrics
(Tangling, RGR) are min-max normalised per system so the paired structure is legible.

Reads per-mouse values from resemblance_levels.get_rows("both") -- the SAME cache
the numeric summary uses, so figure and stats can never disagree.

Run:  cd scripts/mouse_data && conda run -n myosuite python resemblance_figure.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from resemblance_levels import get_rows, METRICS, M1_VARIANTS, _minmax

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
C_M1, C_RNN, C_MLP = "#444444", "#1f77b4", "#ff7f0e"


def panel(ax, rows, key, label, dimless, m1var):
    cmap = {m1var: C_M1, "rnn": C_RNN, "mlp": C_MLP}
    order = (m1var, "rnn", "mlp")
    v = {s: np.array([r["vals"][key][s] for r in rows], float) for s in order}
    if dimless:
        ylab = "level"
    else:                                     # scale-mismatched -> normalise per system
        v = {s: _minmax(v[s]) for s in order}; ylab = "min-max normalised"

    xpos = {m1var: 0, "rnn": 1, "mlp": 2}
    for i in range(len(rows)):                # faint paired connectors
        ax.plot([0, 1, 2], [v[m1var][i], v["rnn"][i], v["mlp"][i]], color="0.75", lw=0.7, zorder=1)
    for s in order:                           # bars = mean, error = SEM, dots = mice
        arr = v[s]; ok = np.isfinite(arr)
        mean = np.nanmean(arr); sem = np.nanstd(arr[ok]) / np.sqrt(max(ok.sum(), 1))
        ax.bar(xpos[s], mean, 0.62, color=cmap[s], alpha=0.35, zorder=2,
               yerr=sem, capsize=4, ecolor=cmap[s], error_kw=dict(lw=1.3))
        jit = np.random.uniform(-0.09, 0.09, len(arr))
        ax.scatter(xpos[s] + jit, arr, s=26, color=cmap[s], edgecolor="white", linewidth=0.6, zorder=3)

    dr = np.abs(v["rnn"] - v[m1var]); dm = np.abs(v["mlp"] - v[m1var])
    ok = np.isfinite(dr) & np.isfinite(dm)
    rnn_w, mlp_w = int(np.sum(dr[ok] < dm[ok])), int(np.sum(dm[ok] < dr[ok]))
    p = (wilcoxon(dr[ok], dm[ok]).pvalue
         if ok.sum() >= 3 and not np.allclose(dr[ok], dm[ok]) else np.nan)
    winner = "RNN" if rnn_w > mlp_w else ("MLP" if mlp_w > rnn_w else "tie")
    star = "*" if (np.isfinite(p) and p < 0.05) else ""
    wc = C_RNN if winner == "RNN" else (C_MLP if winner == "MLP" else "0.3")

    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["M1", "RNN", "MLP"])
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_title(f"{label}{' (unstable)' if key == 'rgr' else ''}", fontsize=12, loc="left", pad=14)
    ax.annotate(f"closer to M1: {winner} ({max(rnn_w, mlp_w)}/{ok.sum()}, p={p:.3f}{star})",
                xy=(0, 1.005), xycoords="axes fraction", fontsize=8.5, color=wc)
    if key == "rgr":
        ax.set_facecolor("#f2f2f2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2, ls="--")


def svcca_panels(ax_scatter, ax_pair, rows):
    """Bottom row: the magnitude-invariant STRUCTURE test (SVCCA obs-null to
    corrected M1). ax_scatter = per-mouse RNN vs MLP; ax_pair = paired summary."""
    rnn = np.array([r["svcca"]["rnn"] for r in rows])
    mlp = np.array([r["svcca"]["mlp"] for r in rows])
    mids = [r["mouse"] for r in rows]
    p = wilcoxon(rnn, mlp).pvalue
    se = lambda a: np.std(a) / np.sqrt(len(a))

    # per-mouse grouped bars
    x = np.arange(len(rows)); w = 0.38
    ax_scatter.bar(x - w/2, rnn, w, color=C_RNN, label="RNN")
    ax_scatter.bar(x + w/2, mlp, w, color=C_MLP, label="MLP")
    ax_scatter.axhline(0, color="gray", lw=0.8)
    ax_scatter.set_xticks(x); ax_scatter.set_xticklabels([f"M{m}" for m in mids], fontsize=8)
    ax_scatter.set_ylabel("SVCCA to M1\n(obs − shuffle null)", fontsize=9)
    ax_scatter.set_title("Structure test — representational similarity to corrected M1, per mouse",
                         fontsize=12, loc="left", pad=10)
    ax_scatter.annotate("both ≈ 0  →  neither aligns with M1 above chance",
                        xy=(0, 1.005), xycoords="axes fraction", fontsize=8.5, color="0.3")
    ax_scatter.legend(frameon=False, fontsize=9, ncol=2)
    ax_scatter.spines[["top", "right"]].set_visible(False)
    ax_scatter.grid(axis="y", alpha=0.2, ls="--")

    # paired RNN vs MLP
    for a, b in zip(rnn, mlp):
        ax_pair.plot([0, 1], [a, b], color="0.75", lw=0.8, zorder=1)
    ax_pair.scatter(np.zeros(len(rnn)), rnn, color=C_RNN, s=42, zorder=3)
    ax_pair.scatter(np.ones(len(mlp)), mlp, color=C_MLP, s=42, zorder=3)
    ax_pair.errorbar([0, 1], [rnn.mean(), mlp.mean()], yerr=[se(rnn), se(mlp)],
                     fmt="s", color="black", ms=9, capsize=5, zorder=4)
    ax_pair.axhline(0, color="gray", lw=0.8)
    ax_pair.set_xlim(-0.4, 1.4); ax_pair.set_xticks([0, 1]); ax_pair.set_xticklabels(["RNN", "MLP"])
    ax_pair.set_ylabel("SVCCA to M1 (obs − null)", fontsize=9)
    sig = "n.s." if p >= 0.05 else f"p={p:.3f}"
    ax_pair.set_title(f"Paired (Wilcoxon p={p:.3f}, {sig})", fontsize=12, loc="left", pad=10)
    ax_pair.spines[["top", "right"]].set_visible(False)
    ax_pair.grid(axis="y", alpha=0.2, ls="--")


def make_figure(rows, m1var, with_svcca=False):
    np.random.seed(0)                          # reproducible dot jitter
    if with_svcca:
        fig = plt.figure(figsize=(14, 12))
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.42, wspace=0.28)
        metric_axes = [fig.add_subplot(gs[r, c]) for r in (0, 1) for c in range(3)]
    else:
        fig, ax2d = plt.subplots(2, 3, figsize=(14, 8.5))
        metric_axes = list(ax2d.ravel())
    for ax, (key, label, dimless) in zip(metric_axes, METRICS):
        panel(ax, rows, key, label, dimless, m1var)
    handles = [Line2D([0], [0], marker="o", ls="", mfc=c, mec="white", ms=8, label=name)
               for c, name in ((C_M1, "M1 (cortex)"), (C_RNN, "RNN"), (C_MLP, "MLP"))]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10,
               bbox_to_anchor=(0.995, 0.995))
    title = ("Does RNN or MLP resemble M1?  "
             f"(n={len(rows)} mice)   M1 = {M1_VARIANTS[m1var]}")
    if with_svcca:
        title = ("Level (top 2 rows) vs Structure (bottom row): does RNN or MLP resemble M1?\n"
                 f"n={len(rows)} mice · M1 = {M1_VARIANTS[m1var]} · bars mean±SEM, dots=mice, lines=paired")
        ax_s = fig.add_subplot(gs[2, :2]); ax_p = fig.add_subplot(gs[2, 2])
        svcca_panels(ax_s, ax_p, rows)
    fig.suptitle(title, fontsize=13, y=0.995)
    if not with_svcca:
        plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    tag = f"{m1var}_svcca" if with_svcca else m1var
    out = OUT / f"paper_resemblance_levels_{tag}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out}")
    return out


if __name__ == "__main__":
    rows = get_rows("full")
    make_figure(rows, "m1_old")
    make_figure(rows, "m1_new")
    make_figure(rows, "m1_new", with_svcca=True)   # the combined level+structure figure
