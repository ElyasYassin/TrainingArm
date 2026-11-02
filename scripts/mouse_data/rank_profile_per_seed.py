"""
rank_profile_per_seed.py
========================
The rank profile with ONE PANEL PER SEED -- the layout of
per_seed_figures.py's 20-panel grids, but drawn as a profile across the mice
instead of a scatter.

Each panel is one trained network: the mice along x ordered by M1, M1's rank in
black (with the spread of its rank over the 25 matched reach draws), and that
single network's rank in colour. Twenty panels per architecture per metric, so
the question "does this particular network order the mice like M1?" can be read
one network at a time.

Ranks rather than levels, because rank is what the correlation in the panel
title is computed on. Pass --levels for the z-scored version.

Outputs (figures_mouse_ephys/):
    rank_profile_perseed_{metric}_{arch}.png       9 figures, 20 panels each

Run:  cd scripts/mouse_data && conda run -n myosuite python rank_profile_per_seed.py [--levels]
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
M1COL = "#111111"
NCOL = 5


def averaged(draws, keys):
    mice = sorted({m for d in draws for m in d}, key=int)
    out = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        out[m] = {s: {k: float(np.nanmean([p[s][k] for p in present if k in p[s]]))
                      for k in keys} for s in present[0]}
    return out


def draw_ranks(draws, mice, mk, sysk):
    """Rank of each mouse for one system, recomputed within every reach draw.

    Used for M1 AND for each network, so the spread bars mean the same thing on
    both sides: variability from which reaches were drawn. Plotting M1's draw
    spread against a draw-AVERAGED model line would make M1 look noisy and the
    model look exact when both are sampling the same reaches.
    """
    R = []
    for d in draws:
        v = np.array([d[m][sysk][mk] if m in d and sysk in d[m] else np.nan
                      for m in mice], float)
        if np.isfinite(v).all():
            R.append(rankdata(v))
    return np.array(R)


def draw_levels(draws, mice, mk, sysk):
    """Same, in z-across-mice units."""
    L = []
    for d in draws:
        v = np.array([d[m][sysk][mk] if m in d and sysk in d[m] else np.nan
                      for m in mice], float)
        if np.isfinite(v).all():
            L.append(z(v))
    return np.array(L)


def m1_draw_ranks(draws, mice, mk):
    return draw_ranks(draws, mice, mk, "m1")


def z(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def figure(avg, draws, mk, mlab, tag, lab, col, levels):
    mice = sorted(avg, key=int)
    m1v = np.array([avg[m]["m1"][mk] for m in mice], float)
    m1r = rankdata(m1v)
    order = np.argsort(m1r)
    labels = [f"M{mice[i]}" for i in order]
    m1R = m1_draw_ranks(draws, mice, mk)
    x = np.arange(len(mice))

    nrow = int(np.ceil(len(SEEDS) / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(3.5 * NCOL, 2.85 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    drawn = 0
    for i, s in enumerate(SEEDS):
        ax = axes[i // NCOL][i % NCOL]
        key = f"{tag}|{s}"
        v = np.array([avg[m][key][mk] if key in avg[m] else np.nan
                      for m in mice], float)
        if not np.isfinite(v).all():
            ax.axis("off")
            continue
        drawn += 1
        rho = spearmanr(m1r, rankdata(v)).correlation
        if levels:
            ax.plot(x, z(m1v)[order], "-o", color=M1COL, lw=2.1, ms=5.5, zorder=5)
            ax.plot(x, z(v)[order], "-o", color=col, lw=1.6, ms=5, zorder=4)
        else:
            ax.errorbar(x, m1R.mean(0)[order], yerr=m1R.std(0)[order], fmt="-o",
                        color=M1COL, lw=2.1, ms=5.5, capsize=2.5, zorder=5)
            ax.plot(x, rankdata(v)[order], "-o", color=col, lw=1.6, ms=5, zorder=4)
            ax.set_ylim(0, 9.3)
        sig = abs(rho) >= 0.738          # p<0.05 two-sided at n=8
        ax.set_title(f"seed {s}   rho={rho:+.2f}", fontsize=9,
                     color=col if sig else "#555555",
                     fontweight="bold" if sig else "normal")
        ax.grid(alpha=.2, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    for j in range(drawn, nrow * NCOL):
        axes[j // NCOL][j % NCOL].axis("off")
    for c in range(NCOL):
        axes[nrow - 1][c].set_xticks(x)
        axes[nrow - 1][c].set_xticklabels(labels, fontsize=7, rotation=90)
    ylab = "level (z across mice)" if levels else "rank (1 = lowest)"
    for r in range(nrow):
        axes[r][0].set_ylabel(ylab, fontsize=8.5)
    kind = "levels" if levels else "ranks"
    fig.suptitle(f"{mlab} — {lab}: each seed in its own panel ({kind})\n"
                 f"black = M1{'' if levels else ' with its reach-draw spread'} · "
                 f"colour = that one trained network · mice ordered by M1 · "
                 "bold title = |rho| >= 0.74, the n=8 significance threshold",
                 fontsize=12.5)
    plt.tight_layout()
    stem = f"rank_profile_perseed_{mk}_{tag}" + ("_levels" if levels else "")
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=145, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def figure_all_arch(avg, draws, mk, mlab, levels):
    """One panel per seed, all three architectures plus M1 in every panel."""
    mice = sorted(avg, key=int)
    m1v = np.array([avg[m]["m1"][mk] for m in mice], float)
    m1r = rankdata(m1v)
    order = np.argsort(m1r)
    labels = [f"M{mice[i]}" for i in order]
    m1R = m1_draw_ranks(draws, mice, mk)
    x = np.arange(len(mice))

    nrow = int(np.ceil(len(SEEDS) / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(3.8 * NCOL, 3.0 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(SEEDS):
        ax = axes[i // NCOL][i % NCOL]
        if levels:
            ax.plot(x, z(m1v)[order], "-o", color=M1COL, lw=2.3, ms=5.5, zorder=6,
                    label="M1")
        else:
            ax.errorbar(x, m1R.mean(0)[order], yerr=m1R.std(0)[order], fmt="-o",
                        color=M1COL, lw=2.3, ms=5.5, capsize=2.5, zorder=6, label="M1")
            ax.set_ylim(0, 9.3)
        bits = []
        for a, (tag, lab, col) in enumerate(ARCH):
            key = f"{tag}|{s}"
            v = np.array([avg[m][key][mk] if key in avg[m] else np.nan
                          for m in mice], float)
            if not np.isfinite(v).all():
                continue
            rho = spearmanr(m1r, rankdata(v)).correlation
            # this network's own spread over the same 25 reach draws
            D = draw_levels(draws, mice, mk, key) if levels \
                else draw_ranks(draws, mice, mk, key)
            ax.errorbar(x + (a - 1) * .07, D.mean(0)[order], yerr=D.std(0)[order],
                        fmt="-o", color=col, lw=1.4, ms=4.2, alpha=.9, capsize=2,
                        zorder=4, label=lab)
            bits.append(f"{rho:+.2f}")
        ax.set_title(f"seed {s}   rho: " + " / ".join(bits), fontsize=8.5,
                     color="#444444")
        ax.grid(alpha=.2, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    for j in range(len(SEEDS), nrow * NCOL):
        axes[j // NCOL][j % NCOL].axis("off")
    for c in range(NCOL):
        axes[nrow - 1][c].set_xticks(x)
        axes[nrow - 1][c].set_xticklabels(labels, fontsize=7, rotation=90)
    ylab = "level (z across mice)" if levels else "rank (1 = lowest)"
    for r in range(nrow):
        axes[r][0].set_ylabel(ylab, fontsize=8.5)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    kind = "levels" if levels else "ranks"
    fig.suptitle(f"{mlab} — one panel per seed, all three architectures plus M1 "
                 f"({kind})\nmice ordered by M1 · rho values in the title are "
                 "GRU+linear / vanilla RNN / feedforward · n=8 needs |rho| >= 0.74\n"
                 "every bar is that system's own spread over the same 25 "
                 "matched reach draws",
                 fontsize=13)
    plt.tight_layout()
    stem = f"rank_profile_perseed_allarch_{mk}" + ("_levels" if levels else "")
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=145, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def main():
    levels = "--levels" in sys.argv
    per_arch = "--per-arch" in sys.argv
    draws = pickle.load(open(HERE / "granularity_full.pkl", "rb"))["per-mouse"]["draws"]
    avg = averaged(draws, [mk for mk, _ in METRICS])
    for mk, mlab in METRICS:
        figure_all_arch(avg, draws, mk, mlab, levels)
        if per_arch:
            for tag, lab, col in ARCH:
                figure(avg, draws, mk, mlab, tag, lab, col, levels)


if __name__ == "__main__":
    main()
