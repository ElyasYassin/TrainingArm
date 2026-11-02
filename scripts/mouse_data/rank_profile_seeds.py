"""
rank_profile_seeds.py
=====================
rank_profile.py, but with every seed drawn as its own line instead of collapsed
into a mean and an error bar.

An error bar says how far the seeds spread; it does not say whether they spread
by wobbling around one shared ordering or by disagreeing about which mouse goes
where. Twenty individual lines answer that directly: if the networks have found
a stable ordering of the mice, the 20 lines lie on top of each other and the
only question is whether that shared line matches M1.

One figure per metric, three panels (one per architecture). Each panel: 20 thin
coloured lines (one trained network) plus M1 in black with the spread of its own
rank over the 25 matched reach draws. Top row ranks, bottom row levels.

Outputs:
    figures_mouse_ephys/rank_profile_seeds_{metric}.png

Run:  cd scripts/mouse_data && conda run -n myosuite python rank_profile_seeds.py
"""
from __future__ import annotations

import json
import pickle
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


def averaged(draws, keys):
    mice = sorted({m for d in draws for m in d}, key=int)
    out = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        out[m] = {s: {k: float(np.nanmean([p[s][k] for p in present if k in p[s]]))
                      for k in keys} for s in present[0]}
    return out


def m1_draw_ranks(draws, mice, mk):
    R = []
    for d in draws:
        v = np.array([d[m]["m1"][mk] if m in d and "m1" in d[m] else np.nan
                      for m in mice], float)
        if np.isfinite(v).all():
            R.append(rankdata(v))
    return np.array(R)


def z(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def figure(avg, draws, mk, mlab):
    mice = sorted(avg, key=int)
    m1v = np.array([avg[m]["m1"][mk] for m in mice], float)
    m1r = rankdata(m1v)
    order = np.argsort(m1r)
    labels = [f"M{mice[i]}" for i in order]
    m1R = m1_draw_ranks(draws, mice, mk)
    x = np.arange(len(mice))

    fig, axes = plt.subplots(2, len(ARCH), figsize=(6.0 * len(ARCH), 9),
                             sharex=True, squeeze=False)
    for a, (tag, lab, col) in enumerate(ARCH):
        ranks, levels, rhos = [], [], []
        for s in SEEDS:
            key = f"{tag}|{s}"
            v = np.array([avg[m][key][mk] if key in avg[m] else np.nan
                          for m in mice], float)
            if not np.isfinite(v).all():
                continue
            ranks.append(rankdata(v))
            levels.append(z(v))
            rhos.append(spearmanr(m1r, rankdata(v)).correlation)
        ranks, levels, rhos = np.array(ranks), np.array(levels), np.array(rhos)

        ax = axes[0][a]
        for r in ranks:
            ax.plot(x, r[order], "-o", color=col, lw=1.0, ms=3.2, alpha=.32, zorder=2)
        ax.errorbar(x, m1R.mean(0)[order], yerr=m1R.std(0)[order], fmt="-o",
                    color=M1COL, lw=2.8, ms=8, capsize=3.5, zorder=6, label="M1")
        ax.set_title(f"{lab}\nrho vs M1: median {np.median(rhos):+.2f}, "
                     f"range [{rhos.min():+.2f}, {rhos.max():+.2f}]", fontsize=10)
        ax.set_ylim(0, 9.4)
        if a == 0:
            ax.set_ylabel("rank among the mice (1 = lowest)", fontsize=9.5)
            ax.legend(fontsize=9, frameon=False, loc="upper left")

        ax = axes[1][a]
        for v in levels:
            ax.plot(x, v[order], "-o", color=col, lw=1.0, ms=3.2, alpha=.32, zorder=2)
        ax.plot(x, z(m1v)[order], "-o", color=M1COL, lw=2.8, ms=8, zorder=6)
        ax.axhline(0, color="#bbbbbb", lw=.8)
        ax.set_xlabel("mouse, ordered by M1", fontsize=9.5)
        if a == 0:
            ax.set_ylabel("level (z across mice)", fontsize=9.5)

    for ax in axes.ravel():
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, rotation=45)
        ax.grid(alpha=.2, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"{mlab} — all 20 seeds drawn individually, M1 in black\n"
                 "thin line = one trained network · M1 bars = spread over the 25 "
                 "matched reach draws", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"rank_profile_seeds_{mk}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved rank_profile_seeds_{mk}.png/.svg")


def main():
    draws = pickle.load(open(HERE / "granularity_full.pkl", "rb"))["per-mouse"]["draws"]
    avg = averaged(draws, [mk for mk, _ in METRICS])
    for mk, mlab in METRICS:
        figure(avg, draws, mk, mlab)


if __name__ == "__main__":
    main()
