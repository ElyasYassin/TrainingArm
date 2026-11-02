"""
arch_link_reach_figure.py
=========================
Figures for arch_link_reach_corr.py.

  arch_link_reach_scatter   2 metrics x 6 architecture pairs. One point per
                            reach, coloured by mouse, plotted as the reach's
                            RANK WITHIN ITS MOUSE -- which is exactly what the
                            within-mouse Spearman sees, so the cloud cannot be
                            inflated by between-animal offsets the way a raw
                            pooled scatter is.

  arch_link_reach_rho       per-mouse rho for every pair, architecture pairs
                            above the rule and the M1 references below it, so
                            the positive control and the null sit on one axis.
                            Marker area is proportional to that mouse's reach
                            count; the diamond is the median.

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_link_reach_figure.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_link_reach_corr import ARCHS, METRICS, load, run_pair, OUT as JSON_OUT  # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL                                    # noqa: E402

LABEL = dict(ARCHS); LABEL["m1_new"] = "M1"
PAIRS = [(a, b) for (a, _), (b, _) in combinations(ARCHS, 2)]
REFS = [(t, "m1_new") for t, _ in ARCHS]


def save(fig, stem):
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def scatter_figure(data, mice, stats):
    fig, axes = plt.subplots(len(METRICS), len(PAIRS),
                             figsize=(3.05 * len(PAIRS), 3.3 * len(METRICS)))
    for row, (mk, mlab) in enumerate(METRICS):
        for col, (a, b) in enumerate(PAIRS):
            ax = axes[row, col]
            for m in mice:
                x = np.array([v[mk] for v in data[m][a]], float)
                y = np.array([v[mk] for v in data[m][b]], float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 3:
                    continue
                # rank within mouse, scaled to [0,1] so mice of different
                # reach counts share one axis
                rx = (rankdata(x[ok]) - 1) / (ok.sum() - 1)
                ry = (rankdata(y[ok]) - 1) / (ok.sum() - 1)
                ax.scatter(rx, ry, s=14, color=MCOL[m], alpha=.75,
                           label=f"M{m}", zorder=3, lw=0)
            ax.plot([0, 1], [0, 1], color="#999999", lw=.8, ls=":", zorder=1)
            s = stats[(mk, a, b)]
            ax.set_xlabel(f"{LABEL[a]}  (within-mouse rank)", fontsize=8)
            ax.set_ylabel(f"{LABEL[b]}  (within-mouse rank)", fontsize=8)
            ax.set_title(f"{mlab} — {LABEL[a]} vs {LABEL[b]}\n"
                         f"med rho={s['median_rho']:+.2f} · "
                         f"{s['n_pos']}/{s['n_mice']} mice > 0\n"
                         f"Z={s['Z']:+.1f}, p={s['p_combined']:.1e}",
                         fontsize=7.5,
                         fontweight="bold" if s["p_combined"] < 0.05 else "normal")
            ax.set_xlim(-.04, 1.04); ax.set_ylim(-.04, 1.04)
            if row == 0 and col == 0:
                ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--")
    n = sum(len(data[m]["gids"]) for m in mice)
    fig.suptitle("Per-reach rotation metrics, architecture vs architecture — "
                 "within-mouse rank scatter\n"
                 f"{n} reaches · {len(mice)} mice · v2 reach filter · "
                 "every system read on the same reaches", fontsize=12)
    plt.tight_layout()
    save(fig, "arch_link_reach_scatter")


def rho_figure(data, mice, stats):
    rows = [(a, b, "arch") for a, b in PAIRS] + [(a, b, "m1") for a, b in REFS]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.4 * len(METRICS), 5.4),
                             sharey=True)
    nmax = max(len(data[m]["gids"]) for m in mice)
    for ax, (mk, mlab) in zip(np.atleast_1d(axes), METRICS):
        ylab = []
        for i, (a, b, kind) in enumerate(rows):
            y = len(rows) - 1 - i
            s = stats[(mk, a, b)]
            for r in s["per_mouse"]:
                ax.scatter(r["rho"], y, s=16 + 90 * r["n"] / nmax,
                           color=MCOL[r["mouse"]], alpha=.8, lw=0, zorder=3,
                           label=f"M{r['mouse']}" if i == 0 else None)
            ax.scatter(s["median_rho"], y, marker="D", s=46, facecolor="none",
                       edgecolor="#222222", lw=1.3, zorder=4)
            star = "*" if s["p_combined"] < 0.05 else ""
            # Z is per metric, so it is annotated inside the panel -- the shared
            # y axis can only carry the pair name.
            ax.text(-0.99, y, f"Z={s['Z']:+.1f}{star}", fontsize=6.5, va="center",
                    ha="left", color="#333333",
                    fontweight="bold" if star else "normal")
            ylab.append(f"{LABEL[a]} vs {LABEL[b]}")
        ax.axvline(0, color="#444444", lw=1, zorder=2)
        ax.axhline(len(REFS) - 0.5, color="#444444", lw=.9, ls="--", zorder=2)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(ylab[::-1], fontsize=8)
        ax.set_xlabel(f"within-mouse Spearman rho over reaches — {mlab}", fontsize=9)
        ax.set_xlim(-1.02, 1.02)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--", axis="x")
        ax.text(0.99, len(rows) - 0.4, "architecture vs architecture", fontsize=8,
                ha="right", va="top", color="#555555", style="italic")
        ax.text(0.99, len(REFS) - 0.7, "vs M1", fontsize=8, ha="right", va="top",
                color="#555555", style="italic")
    np.atleast_1d(axes)[0].legend(fontsize=6.5, frameon=False, ncol=3,
                                  loc="lower right", title="marker area ~ reaches",
                                  title_fontsize=6.5)
    fig.suptitle("One point per mouse — networks covary reach by reach, M1 does not\n"
                 "diamond = median across mice · dashed rule separates the positive "
                 "control from the null", fontsize=12)
    plt.tight_layout()
    save(fig, "arch_link_reach_rho")


def main():
    data = load()
    mice = sorted(data, key=int)
    stats = {}
    for mk, _ in METRICS:
        for a, b in PAIRS + REFS:
            r = run_pair(data, mice, a, b, mk)
            if r is not None:
                stats[(mk, a, b)] = r
    scatter_figure(data, mice, stats)
    rho_figure(data, mice, stats)
    print(f"stats reloaded from the same code path as {JSON_OUT.name}")


if __name__ == "__main__":
    main()
