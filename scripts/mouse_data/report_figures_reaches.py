"""
report_figures_reaches.py
=========================
The report's per-seed correlation figures, rebuilt on the per-reach-then-average
estimator.

per_seed_figures.py draws the same two views from granularity_full.pkl, where a
mouse's value comes from 25 draws of an 8-reach joint jPCA fit. Here the values
come from permouse_from_reaches.json: every reach scored on its own, median over
the mouse. Like-for-like otherwise -- same layout, same Pearson r, one dot per
mouse, one panel per seed -- so the two sets of figures can be put side by side
and the difference read off.

What changes relative to the report version:
  * all 8 mice in every panel (M159 and M164 are no longer fit with nj=2)
  * all five metrics (the jPCA three now exist per reach)
  * four architectures (RNN as well as the report's three)

  grid    one figure per metric x architecture: 20 panels, one per seed
  strip   one figure per metric: every seed's r as a dot, by architecture,
          with the mean and its 95% CI

Outputs (figures_mouse_ephys/):
    report_seeds_reaches_{metric}_{arch}.png     20 figures
    report_seed_strip_reaches_{metric}.png        5 figures

Run:  cd scripts/mouse_data && conda run -n myosuite python report_figures_reaches.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, t as tdist

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
RAW = "--raw" in sys.argv
SRC = HERE / ("permouse_from_reaches_raw.json" if RAW
              else "permouse_from_reaches.json")
SUF = "_raw" if RAW else ""

ARCH = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"), ("mlp", "feedforward", "#d1660d")]
METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
           ("antisym", "Antisymmetry"), ("circ", "Circulation"),
           ("tangling", "Tangling")]
GREY = "#9aa2ab"
NCOL = 5
STAT = "median"


def vals(d, mice, sysk, mk):
    return np.array([d["levels"][m][sysk][mk][STAT] for m in mice], float)


def grid_figure(d, mice, mk, mlab, tag, lab, col):
    seeds = d["seeds"]
    y = vals(d, mice, "m1", mk)
    nrow = int(np.ceil(len(seeds) / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(3.6 * NCOL, 2.9 * nrow),
                             squeeze=False)
    for i, s in enumerate(seeds):
        ax = axes[i // NCOL][i % NCOL]
        x = vals(d, mice, f"{tag}|{s}", mk)
        ok = np.isfinite(x) & np.isfinite(y)
        r, p = pearsonr(x[ok], y[ok])
        sig = p < 0.05
        c = col if sig else GREY
        ax.scatter(x[ok], y[ok], s=34, color=c, alpha=.85, lw=0, zorder=3)
        for xi, yi, m in zip(x[ok], y[ok], np.array(mice)[ok]):
            ax.annotate(f"M{m}", (xi, yi), fontsize=6.5, xytext=(0, 6),
                        textcoords="offset points", ha="center", color="#555")
        b, a = np.polyfit(x[ok], y[ok], 1)
        xs = np.linspace(x[ok].min(), x[ok].max(), 2)
        ax.plot(xs, a + b * xs, color=c, lw=1.6, zorder=4)
        ax.set_title(f"seed {s}   r={r:+.2f}  p={p:.3f}", fontsize=9,
                     color=c if sig else "#555",
                     fontweight="bold" if sig else "normal")
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18, ls="--")
    for j in range(len(seeds), nrow * NCOL):
        axes[j // NCOL][j % NCOL].axis("off")
    for r_ in range(nrow):
        axes[r_][0].set_ylabel(f"M1 {mlab}", fontsize=8)
    for c_ in range(NCOL):
        axes[nrow - 1][c_].set_xlabel(f"network {mlab}", fontsize=8)
    fig.suptitle(f"{mlab} — {lab}: all 20 trained networks\n"
                 f"x = network's {mlab}, y = M1's {mlab}; each dot is one mouse "
                 f"(per-reach score, median over the mouse's reaches"
                 + (", NO per-unit z-score" if RAW else "") + ") · "
                 f"{len(mice)} mice", fontsize=12.5)
    plt.tight_layout()
    stem = f"report_seeds_reaches{SUF}_{mk}_{tag}"
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=145, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}")


def strip_figure(d, mice, mk, mlab):
    seeds = d["seeds"]
    y = vals(d, mice, "m1", mk)
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for i, (tag, lab, col) in enumerate(ARCH):
        rs = np.array([pearsonr(vals(d, mice, f"{tag}|{s}", mk), y)[0] for s in seeds])
        ps = np.array([pearsonr(vals(d, mice, f"{tag}|{s}", mk), y)[1] for s in seeds])
        jitter = np.linspace(-.17, .17, len(rs))
        ax.scatter(i + jitter, rs, s=42, color=col, alpha=.75, zorder=3,
                   edgecolor="white", linewidth=.5)
        m, sd = rs.mean(), rs.std(ddof=1)
        h = tdist.ppf(0.975, rs.size - 1) * sd / np.sqrt(rs.size)
        ax.plot([i - .3, i + .3], [m, m], "-", color=col, lw=3, zorder=5)
        ax.plot([i, i], [m - h, m + h], "-", color=col, lw=1.8, zorder=4)
        ax.annotate(f"{m:+.2f}\n{int((rs > 0).sum())}/{rs.size} > 0\n"
                    f"{int((ps < .05).sum())}/{rs.size} sig",
                    (i, max(rs.max(), m + h)), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8.4, color=col,
                    fontweight="bold")
    ax.axhline(0, color="#3a4149", lw=1.2)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=10)
    ax.set_ylim(-1.15, 1.35)
    ax.set_ylabel(f"r vs M1 across {len(mice)} mice", fontsize=10)
    ax.set_title(f"{mlab} — every trained network shown individually "
                 + ("(per-reach estimator, NO per-unit z-score)\n" if RAW
                    else "(per-reach estimator)\n")
                 + "each dot is one seed; bar = mean, whisker = 95% CI",
                 fontsize=11.5, loc="left")
    ax.grid(alpha=.22, axis="y")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    stem = f"report_seed_strip_reaches{SUF}_{mk}"
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}")


def main():
    d = json.load(open(SRC))
    mice = d["mice"]
    print(f"{len(mice)} mice, {len(d['seeds'])} seeds, per-reach estimator\n")
    for mk, mlab in METRICS:
        print(mlab)
        strip_figure(d, mice, mk, mlab)
        for tag, lab, col in ARCH:
            grid_figure(d, mice, mk, mlab, tag, lab, col)


if __name__ == "__main__":
    main()
