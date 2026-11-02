"""
m1_bymouse_figures.py
=====================
One figure per mouse. Each file contains that mouse alone -- no other animal's
points appear anywhere in it.

    m1_bymouse_<grain>_M<mouse>.png

Layout inside a file: rows = metrics, columns = architectures, so the whole of
one animal's model-vs-M1 comparison is on a single page. Reach grain has 2 rows
(circulation, tangling -- the only metrics defined on one reach); chunk grain
has 5.

Each panel is raw metric units for that mouse, with its own r, p and n. The fit
is solid when p < 0.05, dashed otherwise, and is omitted below n = 6 so the
n = 4 chunk panels cannot be read as trends.

Run:  cd scripts/mouse_data && conda run -n myosuite python m1_bymouse_figures.py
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


def mouse_figure(d, pts, m, grain, metrics, sub):
    stats = {(r["metric"], r["arch"]): r for r in d[grain] if r["mouse"] == m}
    fig, axes = plt.subplots(len(metrics), len(ARCHS),
                             figsize=(3.15 * len(ARCHS), 2.75 * len(metrics)),
                             squeeze=False)
    n_shown = None
    for i, (mk, mlab) in enumerate(metrics):
        for j, (tag, alab) in enumerate(ARCHS):
            ax = axes[i][j]
            x = np.asarray(pts[m]["m1"][mk], float)
            y = np.asarray(pts[m][tag][mk], float)
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            n_shown = len(x)
            ax.scatter(x, y, s=34, color=MCOL[m], alpha=.85, lw=0, zorder=3)
            st = stats.get((mk, tag))
            if st and len(x) >= MIN_FIT:
                b, a = np.polyfit(x, y, 1)
                xs = np.linspace(x.min(), x.max(), 2)
                ax.plot(xs, a + b * xs, color="#333333", lw=1.2, zorder=4,
                        ls="-" if st["p_pearson"] < 0.05 else "--")
            ttl = f"{mlab} · {alab}"
            if st:
                ttl += (f"\nr={st['r']:+.2f}{'*' if st['p_pearson'] < 0.05 else ''} · "
                        f"rho={st['rho']:+.2f} · n={st['n']}")
            ax.set_title(ttl, fontsize=8.5,
                         fontweight="bold" if st and st["p_pearson"] < 0.05 else "normal")
            ax.set_xlabel(f"M1 {mlab}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"model {mlab}", fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    fig.suptitle(f"M{m} only — model vs M1, {grain} ({sub}) · n={n_shown} points\n"
                 f"raw metric units · solid fit = p < 0.05, dashed = not · "
                 f"no fit below n={MIN_FIT}", fontsize=12)
    plt.tight_layout()
    stem = f"m1_bymouse_{grain}_M{m}"
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def main():
    d = json.load(open(JSON))
    mice = sorted({r["mouse"] for r in d["chunks3"]}, key=int)
    for grain, metrics, pkey, sub in GRAINS:
        for m in mice:
            mouse_figure(d, d[pkey], m, grain, metrics, sub)


if __name__ == "__main__":
    main()
