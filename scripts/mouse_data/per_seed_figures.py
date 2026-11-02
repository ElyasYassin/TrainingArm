"""
per_seed_figures.py
===================
Every seed shown individually, rather than summarised.

The effect-size figures report a mean over 20 trained networks with an interval.
That hides whether the effect is present in most networks or carried by a few,
which is the question that matters once the sampling unit is the trained network.
Two views, both on the averaged per-mouse estimator (metric averaged over the 25
reach subsets, so each seed contributes one correlation over 8 mice):

  strip    one figure per metric: every seed's r as a dot, by architecture, with
           the mean and its 95% CI. Consistency at a glance.

  grid     one figure per metric x architecture: 20 small scatters, one per seed,
           each showing that network's 8 mice against M1 with its own fit line
           and r. The actual clouds behind every summary number.

Outputs (figures_mouse_ephys/):
    report_seed_strip_{metric}.png / .svg              3 figures
    report_seeds_{metric}_{arch}.png / .svg            9 figures

Run:  cd scripts/mouse_data && python per_seed_figures.py
      (base env is fine -- reads the cached pickle, no torch)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, t as tdist

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
PKL = HERE / "granularity_full.pkl"

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
GREY = "#9aa2ab"


def averaged_per_mouse(draws):
    mice = sorted({m for d in draws for m in d}, key=int)
    avg = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        if not present:
            continue
        avg[m] = {s: {mk: float(np.nanmean([p[s][mk] for p in present]))
                      for mk, _ in METRICS}
                  for s in present[0]}
    return avg


def seed_series(avg, mk, tag, seed):
    """(x, y) over mice for one seed; y is M1."""
    ms = sorted(avg, key=int)
    key = f"{tag}|{seed}"
    x = np.array([avg[m][key][mk] for m in ms if key in avg[m]], float)
    y = np.array([avg[m]["m1"][mk] for m in ms if key in avg[m]], float)
    g = np.isfinite(x) & np.isfinite(y)
    return x[g], y[g], [m for m in ms if key in avg[m]]


def strip_figure(avg, mk, mlab):
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for i, (tag, lab, col) in enumerate(ARCH):
        rs = []
        for s in SEEDS:
            x, y, _ = seed_series(avg, mk, tag, s)
            if x.size >= 4 and np.ptp(x) > 0:
                rs.append(pearsonr(x, y)[0])
        if not rs:
            continue
        rs = np.array(rs)
        jitter = np.linspace(-.17, .17, len(rs))
        ax.scatter(i + jitter, rs, s=42, color=col, alpha=.75, zorder=3,
                   edgecolor="white", linewidth=.5)
        m, sd = rs.mean(), rs.std(ddof=1)
        h = tdist.ppf(0.975, rs.size - 1) * sd / np.sqrt(rs.size)
        ax.plot([i - .3, i + .3], [m, m], "-", color=col, lw=3, zorder=5)
        ax.plot([i, i], [m - h, m + h], "-", color=col, lw=1.8, zorder=4)
        ax.annotate(f"{m:+.2f}\n{int((rs > 0).sum())}/{rs.size} > 0",
                    (i, max(rs.max(), m + h)), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8.6, color=col,
                    fontweight="bold")
    ax.axhline(0, color="#3a4149", lw=1.2)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=10)
    ax.set_ylabel(f"r vs M1 across 8 mice", fontsize=10)
    ax.set_title(f"{mlab} — every trained network shown individually\n"
                 "each dot is one seed; bar = mean, whisker = 95% CI",
                 fontsize=11.5, loc="left")
    ax.grid(alpha=.22, axis="y")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"report_seed_strip_{mk}.{ext}",
                    dpi=165 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report_seed_strip_{mk}")


def grid_figure(avg, mk, mlab, tag, lab, col):
    ncol, nrow = 5, 4
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.6 * nrow),
                            squeeze=False)
    for idx, s in enumerate(SEEDS[:nrow * ncol]):
        ax = axs[idx // ncol][idx % ncol]
        x, y, mice = seed_series(avg, mk, tag, s)
        if x.size < 4 or np.ptp(x) == 0:
            ax.axis("off")
            continue
        r, p = pearsonr(x, y)
        c = col if p < 0.05 else GREY
        ax.scatter(x, y, s=34, color=c, alpha=.85, zorder=3,
                   edgecolor="white", linewidth=.5)
        b1, b0 = np.polyfit(x, y, 1)
        xr = np.linspace(x.min(), x.max(), 40)
        ax.plot(xr, b1 * xr + b0, "-", color=c, lw=1.7, zorder=4)
        for xi, yi, m in zip(x, y, mice):
            ax.annotate(f"M{m}", (xi, yi), fontsize=5.6, color="#6b737d",
                        xytext=(2.5, 2.5), textcoords="offset points")
        ax.set_title(f"seed {s}   r={r:+.2f}  p={p:.3f}",
                     fontsize=8.4, loc="left",
                     color=c if p < 0.05 else "#6b737d")
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for idx in range(len(SEEDS), nrow * ncol):
        axs[idx // ncol][idx % ncol].axis("off")
    fig.suptitle(f"{mlab} — {lab}: all {len(SEEDS)} trained networks\n"
                 f"x = network's {mlab}, y = M1's {mlab}; each dot is one mouse "
                 "(metric averaged over 25 reach subsets)",
                 fontsize=12, y=1.005)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"report_seeds_{mk}_{tag}.{ext}",
                    dpi=145 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report_seeds_{mk}_{tag}")


def main():
    store = pickle.load(open(PKL, "rb"))
    avg = averaged_per_mouse(store["per-mouse"]["draws"])
    print(f"{len(avg)} mice, {len(SEEDS)} seeds\n")
    for mk, mlab in METRICS:
        strip_figure(avg, mk, mlab)
        for tag, lab, col in ARCH:
            grid_figure(avg, mk, mlab, tag, lab, col)
        # consistency summary
        print(f"\n  {mlab}")
        for tag, lab, _ in ARCH:
            rs, ps = [], []
            for s in SEEDS:
                x, y, _ = seed_series(avg, mk, tag, s)
                if x.size >= 4 and np.ptp(x) > 0:
                    r, p = pearsonr(x, y)
                    rs.append(r); ps.append(p)
            rs, ps = np.array(rs), np.array(ps)
            print(f"    {lab:16s} mean {rs.mean():+.3f}  range "
                  f"[{rs.min():+.2f}, {rs.max():+.2f}]  "
                  f"{int((rs > 0).sum())}/{rs.size} positive  "
                  f"{int((ps < 0.05).sum())}/{rs.size} individually sig")
        print()


if __name__ == "__main__":
    main()
