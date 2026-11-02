"""
m1_permouse_grain_scatter.py
============================
The raw scatters behind m1_permouse_grain.py -- model metric against that
mouse's M1 metric, so the correlations can be read as point clouds rather than
as numbers in a table.

Two kinds of figure:

  m1_permouse_scatter_<grain>_<metric>
        6 mice x 4 architectures, RAW metric units, one panel per cell. This is
        the honest view of a single cell: you can see whether an r is carried by
        a cloud or by one outlying block. Fitted line drawn only where n >= 6,
        because a line through 4 points invites over-reading.

  m1_permouse_scatter_<grain>_overview
        every metric x architecture in one figure, with each mouse's values
        Z-SCORED WITHIN THAT MOUSE before pooling. Z-scoring per mouse removes
        each animal's own mean and scale, which is what makes pooling legitimate
        here -- the pooled slope is then the within-mouse relationship, with no
        between-animal component. Mouse identity is kept as colour.

Run:  cd scripts/mouse_data && conda run -n myosuite python m1_permouse_grain_scatter.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from m1_permouse_grain import ARCHS, CHUNK_METRICS, REACH_METRICS, OUT as JSON  # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL                                  # noqa: E402

GRAINS = [("reaches", REACH_METRICS, "points_reaches", "1 point = 1 reach"),
          ("chunks3", CHUNK_METRICS, "points_chunks3", "1 point = a 3-reach block")]
MIN_FIT = 6


def save(fig, stem):
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def xy(pts, m, tag, mk):
    x = np.asarray(pts[m]["m1"][mk], float)
    y = np.asarray(pts[m][tag][mk], float)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def zs(v):
    s = v.std()
    return (v - v.mean()) / (s if s > 1e-12 else 1.0)


def metric_figure(d, pts, mice, grain, mk, mlab, sub):
    stats = {(r["mouse"], r["arch"]): r for r in d[grain] if r["metric"] == mk}
    fig, axes = plt.subplots(len(mice), len(ARCHS),
                             figsize=(3.0 * len(ARCHS), 2.55 * len(mice)))
    for i, m in enumerate(mice):
        for j, (tag, alab) in enumerate(ARCHS):
            ax = axes[i, j]
            x, y = xy(pts, m, tag, mk)
            ax.scatter(x, y, s=26, color=MCOL[m], alpha=.85, lw=0, zorder=3)
            st = stats.get((m, tag))
            if st and len(x) >= MIN_FIT:
                b, a = np.polyfit(x, y, 1)
                xs = np.linspace(x.min(), x.max(), 2)
                ax.plot(xs, a + b * xs, color="#333333", lw=1.1, zorder=4,
                        ls="-" if st["p_pearson"] < 0.05 else "--")
            if st:
                ax.set_title(f"M{m} · {alab}   r={st['r']:+.2f}"
                             f"{'*' if st['p_pearson'] < 0.05 else ''}  (n={st['n']})",
                             fontsize=8.5,
                             fontweight="bold" if st["p_pearson"] < 0.05 else "normal")
            else:
                ax.set_title(f"M{m} · {alab}", fontsize=8.5)
            if i == len(mice) - 1:
                ax.set_xlabel(f"M1 {mlab}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"model {mlab}", fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    fig.suptitle(f"{mlab} — model vs M1 within each mouse · {grain} ({sub})\n"
                 "raw metric units · solid fit = p < 0.05, dashed = not · "
                 f"no fit drawn below n={MIN_FIT}", fontsize=12)
    plt.tight_layout()
    save(fig, f"m1_permouse_scatter_{grain}_{mk}")


def overview_figure(d, pts, mice, grain, metrics, sub):
    stats = {(r["metric"], r["mouse"], r["arch"]): r for r in d[grain]}
    fig, axes = plt.subplots(len(metrics), len(ARCHS),
                             figsize=(3.05 * len(ARCHS), 2.75 * len(metrics)),
                             squeeze=False)
    for i, (mk, mlab) in enumerate(metrics):
        for j, (tag, alab) in enumerate(ARCHS):
            ax = axes[i][j]
            X, Y = [], []
            for m in mice:
                x, y = xy(pts, m, tag, mk)
                if len(x) < 3:
                    continue
                zx, zy = zs(x), zs(y)
                ax.scatter(zx, zy, s=22, color=MCOL[m], alpha=.8, lw=0, zorder=3,
                           label=f"M{m}" if i == 0 and j == 0 else None)
                X.append(zx); Y.append(zy)
            X, Y = np.concatenate(X), np.concatenate(Y)
            b, a = np.polyfit(X, Y, 1)
            xs = np.linspace(X.min(), X.max(), 2)
            ax.plot(xs, a + b * xs, color="#222222", lw=1.3, zorder=4)
            ax.axhline(0, color="#bbbbbb", lw=.7, zorder=1)
            ax.axvline(0, color="#bbbbbb", lw=.7, zorder=1)
            rs = [stats[(mk, m, tag)]["r"] for m in mice if (mk, m, tag) in stats]
            pooled = float(np.corrcoef(X, Y)[0, 1])
            ax.set_title(f"{mlab} · {alab}\n"
                         f"pooled r={pooled:+.2f} · med={np.median(rs):+.2f} "
                         f"({sum(v > 0 for v in rs)}/{len(rs)}>0)", fontsize=8)
            if i == len(metrics) - 1:
                ax.set_xlabel("M1  (z within mouse)", fontsize=8)
            if j == 0:
                ax.set_ylabel("model  (z within mouse)", fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    axes[0][0].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")
    fig.suptitle(f"Model vs M1, every metric x architecture · {grain} ({sub})\n"
                 "each mouse z-scored within itself before pooling, so the slope is "
                 "the within-mouse relationship only", fontsize=12)
    plt.tight_layout()
    save(fig, f"m1_permouse_scatter_{grain}_overview")


def main():
    d = json.load(open(JSON))
    mice = sorted({r["mouse"] for r in d["chunks3"]}, key=int)
    for grain, metrics, pkey, sub in GRAINS:
        pts = d[pkey]
        overview_figure(d, pts, mice, grain, metrics, sub)
        for mk, mlab in metrics:
            metric_figure(d, pts, mice, grain, mk, mlab, sub)


if __name__ == "__main__":
    main()
