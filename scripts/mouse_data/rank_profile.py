"""
rank_profile.py
===============
The consensus-ranking panel redrawn with M1 as a SERIES rather than as the axis.

In seed_rank_levels_*.png M1 is the x axis, so its own uncertainty is invisible
and it looks like a fixed reference the models are scored against. Here all four
systems are plotted the same way: mice along x (ordered by M1), rank on y, one
line per system.

Spread bars are each system's own resampling variability:
    M1          rank recomputed in each of the 25 matched reach draws
    networks    rank recomputed in each of the 20 seeds (on draw-averaged values)
They are not the same kind of interval -- M1's is reach sampling, the networks'
is training seed -- but both answer "how firmly is this mouse's rank pinned?",
and M1's turns out to be far from firm.

A second row shows the same thing in levels (z across mice) rather than ranks,
since ranks hide how far apart the mice actually are.

Outputs:
    figures_mouse_ephys/rank_profile_{metric}.png

Run:  cd scripts/mouse_data && conda run -n myosuite python rank_profile.py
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
M1COL = "#222222"


def averaged(draws, keys):
    mice = sorted({m for d in draws for m in d}, key=int)
    out = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        out[m] = {s: {k: float(np.nanmean([p[s][k] for p in present if k in p[s]]))
                      for k in keys} for s in present[0]}
    return out


def m1_draw_ranks(draws, mice, mk):
    """Rank of each mouse's M1 value, recomputed within every draw."""
    R = []
    for d in draws:
        v = np.array([d[m]["m1"][mk] if m in d and "m1" in d[m] else np.nan
                      for m in mice], float)
        if np.isfinite(v).all():
            R.append(rankdata(v))
    return np.array(R)


def model_seed_ranks(avg, mice, mk, tag):
    R = []
    for s in SEEDS:
        key = f"{tag}|{s}"
        v = np.array([avg[m][key][mk] if key in avg[m] else np.nan for m in mice], float)
        if np.isfinite(v).all():
            R.append(rankdata(v))
    return np.array(R)


def zlevels(vals):
    return (vals - vals.mean()) / (vals.std() + 1e-12)


def figure(avg, draws, mk, mlab):
    mice = sorted(avg, key=int)
    m1v = np.array([avg[m]["m1"][mk] for m in mice], float)
    m1r = rankdata(m1v)
    order = np.argsort(m1r)
    labels = [f"M{mice[i]}" for i in order]

    m1R = m1_draw_ranks(draws, mice, mk)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 9), sharex=True)

    # ---- ranks -------------------------------------------------------------
    ax = axes[0]
    ax.errorbar(range(len(mice)), m1R.mean(0)[order], yerr=m1R.std(0)[order],
                fmt="-o", color=M1COL, lw=2.6, ms=9, capsize=3.5, zorder=6,
                label=f"M1  (spread over {len(m1R)} reach draws)")
    for a, (tag, lab, col) in enumerate(ARCH):
        R = model_seed_ranks(avg, mice, mk, tag)
        rho = spearmanr(m1r, R.mean(0)).correlation
        ax.errorbar(np.arange(len(mice)) + (a - 1) * .09, R.mean(0)[order],
                    yerr=R.std(0)[order], fmt="-o", color=col, lw=1.4, ms=6,
                    alpha=.9, capsize=2.5, zorder=3,
                    label=f"{lab}  (20 seeds)   rho vs M1 = {rho:+.2f}")
    ax.set_ylabel("rank among the mice (1 = lowest)", fontsize=9.5)
    ax.set_title(f"{mlab} — every system ranked the same way, with its own spread",
                 fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.set_ylim(0, 9.6)

    # ---- levels ------------------------------------------------------------
    ax = axes[1]
    ax.plot(range(len(mice)), zlevels(m1v)[order], "-o", color=M1COL, lw=2.6,
            ms=9, zorder=6, label="M1")
    for a, (tag, lab, col) in enumerate(ARCH):
        V = []
        for s in SEEDS:
            key = f"{tag}|{s}"
            v = np.array([avg[m][key][mk] if key in avg[m] else np.nan for m in mice])
            if np.isfinite(v).all():
                V.append(zlevels(v))
        V = np.array(V)
        ax.errorbar(np.arange(len(mice)) + (a - 1) * .09, V.mean(0)[order],
                    yerr=V.std(0)[order], fmt="-o", color=col, lw=1.4, ms=6,
                    alpha=.9, capsize=2.5, zorder=3, label=lab)
    ax.axhline(0, color="#bbbbbb", lw=.8)
    ax.set_ylabel("level (z across mice)", fontsize=9.5)
    ax.set_xlabel("mouse, ordered by M1", fontsize=9.5)
    ax.set_title("the same data as levels — ranks hide how close the mice are",
                 fontsize=10.5)
    ax.legend(fontsize=8.5, frameon=False, ncol=4)

    for ax_ in axes:
        ax_.set_xticks(range(len(mice)))
        ax_.set_xticklabels(labels, fontsize=9)
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8)
    fig.suptitle(f"{mlab} — M1 shown as a series, not as the axis", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"rank_profile_{mk}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved rank_profile_{mk}.png/.svg   "
          f"(M1 mean rank sd over draws = {m1R.std(0).mean():.2f})")


def main():
    draws = pickle.load(open(HERE / "granularity_full.pkl", "rb"))["per-mouse"]["draws"]
    avg = averaged(draws, [mk for mk, _ in METRICS])
    for mk, mlab in METRICS:
        figure(avg, draws, mk, mlab)


if __name__ == "__main__":
    main()
