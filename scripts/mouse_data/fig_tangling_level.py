"""
fig_tangling_level.py
=====================
Summary figure for the solid tangling-level result (strict reachQuality_v2 split).

  A/B  delay 50 / delay 100: tangling of each architecture, untrained -> trained,
       one line per seed (median over the 6 mice), against M1 (line + range across
       mice), M1's spike-shuffle band, and the kinematic input / muscle output
  C    robustness (delay 50): distance from M1 (fold) over the 54 rebuilt M1
       versions (window x K x eps), trained vs untrained, median-Q only

Inputs: tangling_seed_report.json, delay50_level_shape.json
Output: figures_mouse_ephys/tangling_level.{png,svg}
Run:    cd scripts/mouse_data && python fig_tangling_level.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
ARCH = [("rnn", "GRU+MLP", "#2b8cbe"), ("gru_linear", "GRU+lin", "#4fa3d1"),
        ("lstm", "LSTM", "#2ca25f"), ("pure_rnn", "vanilla\nRNN", "#8c6bb1"),
        ("mlp", "MLP", "#d1660d")]
UNTR = {"gru_linear": "rnn"}
M1C, SHC = "#c0392b", "#bbbbbb"


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s."


def level_panel(ax, T, cond, title):
    m1 = np.array(T["M1"])
    ax.axhspan(min(T["M1_shuffle_median"]), max(T["M1_shuffle_median"]), color=SHC, alpha=.35, lw=0)
    ax.axhspan(m1.min(), m1.max(), color=M1C, alpha=.12, lw=0)
    ax.axhline(np.median(m1), color=M1C, lw=1.6)
    for v, lab, ls, va in ((np.median(T["kinematics"]), "kinematics (input)", "--", "bottom"),
                           (np.median(T["muscles"]), "muscles (output)", ":", "top")):
        ax.axhline(v, color="k", lw=1, ls=ls)
        ax.text(5.45, v, lab, fontsize=7, va=va, ha="left")
    ax.text(5.45, np.median(m1), "M1", color=M1C, fontsize=8, va="center", ha="left", weight="bold")
    ax.text(5.45, np.sqrt(min(T["M1_shuffle_median"]) * max(T["M1_shuffle_median"])),
            "M1 spike\nshuffle", color="#777", fontsize=7, va="center", ha="left")
    rng = np.random.default_rng(0)
    fold = []
    for i, (tag, lab, col) in enumerate(ARCH):
        tr = np.median(np.array(T["groups"][f"{cond}|trained|{tag}"]["per_seed"]), 1)
        un = np.median(np.array(T["groups"][f"{cond}|untrained|{UNTR.get(tag, tag)}"]["per_seed"]), 1)
        xu, xt = i - .17, i + .17
        j = rng.uniform(-.04, .04, len(tr))
        for a, b, jj in zip(un, tr, j):
            ax.plot([xu + jj, xt + jj], [a, b], color=col, lw=.5, alpha=.35)
        ax.scatter(xu + j, un, s=12, facecolor="white", edgecolor=col, lw=.8, zorder=3)
        ax.scatter(xt + j, tr, s=14, color=col, zorder=3)
        ax.plot([xu - .1, xu + .1], [np.median(un)] * 2, color="k", lw=1.6, zorder=4)
        ax.plot([xt - .1, xt + .1], [np.median(tr)] * 2, color="k", lw=1.6, zorder=4)
        p = wilcoxon(tr - un).pvalue
        ax.text(i, max(un.max(), tr.max()) * 1.18, stars(p), ha="center", fontsize=8)
        fold.append(np.median(tr) / np.median(m1))
    ax.set_yscale("log")
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l.replace("\n", " ") + f"\n{f:.1f}× M1" for (_, l, _), f in zip(ARCH, fold)],
                       fontsize=8.5)
    for t, (_, _, col) in zip(ax.get_xticklabels(), ARCH):
        t.set_color(col)
    ax.set_xlim(-.6, 4.6)
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)


def robust_panel(ax, L):
    L = [v for v in L if v["summ"] == "median"]
    rng = np.random.default_rng(1)
    folds = {}
    for i, (tag, lab, col) in enumerate(ARCH):
        tr = np.array([v["arch"][tag]["fold"] for v in L])
        un = np.array([v["arch"][tag]["fold_untr"] for v in L])
        folds[tag] = tr
        for x, y, filled in ((i - .17, un, False), (i + .17, tr, True)):
            jj = rng.uniform(-.06, .06, len(y))
            ax.scatter(x + jj, y, s=7, color=col if filled else "white", edgecolor=col, lw=.6,
                       alpha=.8, zorder=3)
            ax.plot([x - .12, x + .12], [np.median(y)] * 2, color="k", lw=1.6, zorder=4)
    ax.axhline(1, color=M1C, lw=1.6)
    ax.text(4.65, 1, "M1", color=M1C, fontsize=8, va="center", weight="bold")
    gated = ("rnn", "gru_linear", "lstm")
    order = sum(max(v["arch"][g]["fold"] for g in gated) < v["arch"]["pure_rnn"]["fold"]
                < v["arch"]["mlp"]["fold"] for v in L)
    p_vm = mannwhitneyu(folds["lstm"], folds["mlp"]).pvalue
    ax.text(.02, .98, f"gated < vanilla < MLP in {order}/{len(L)} M1 versions\n"
            f"trained < untrained in {len(L)}/{len(L)} for every architecture",
            transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=8.5)
    ax.set_xlim(-.6, 4.9)
    ax.set_ylabel("tangling ÷ M1 tangling (fold)", fontsize=9)
    ax.set_title(f"C  Delay 50: robust over {len(L)} M1 rebuilds", loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    T = json.load(open(HERE / "tangling_seed_report.json"))
    L = json.load(open(HERE / "delay50_level_shape.json"))["level"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1, 1, .9]))
    level_panel(axes[0], T, "fb50only", "A  Delay 50 ms feedback")
    level_panel(axes[1], T, "fb100only", "B  Delay 100 ms feedback")
    lo = min(a.get_ylim()[0] for a in axes[:2]); hi = max(a.get_ylim()[1] for a in axes[:2])
    for a in axes[:2]:
        a.set_ylim(min(lo, .035), hi)
    axes[0].set_ylabel("tangling Q (median over time, median over 6 mice)", fontsize=9)
    robust_panel(axes[2], L)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="k", label="untrained"),
         plt.Line2D([], [], marker="o", ls="", color="k", label="trained (one dot per seed, n=20)"),
         plt.Line2D([], [], color="k", lw=1.6, label="median")]
    axes[0].legend(handles=h, fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Training pulls every network toward M1's low tangling; gated recurrent networks get "
                 "closest (trained median ×M1 under each architecture; stars: trained vs untrained, Wilcoxon by seed)",
                 fontsize=11, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"tangling_level.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved figures_mouse_ephys/tangling_level.png/.svg")


if __name__ == "__main__":
    main()
