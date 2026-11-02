"""
m1_permouse_grain_figure.py
===========================
Figures for m1_permouse_grain.py.

  m1_permouse_grain_heat    mice x architecture heat map of the within-mouse
                            model-vs-M1 correlation, one panel per metric.
                            Reach grain on the top row (2 metrics), chunk grain
                            below (5 metrics). Every cell is annotated with its
                            r; a box marks p < 0.05. The per-mouse n is printed
                            on the y axis, because at chunk grain it ranges from
                            4 to 30 and the cells are not comparable without it.

  m1_permouse_grain_funnel  the same numbers plotted against n, with the p<0.05
                            critical-r envelope drawn on top. A real effect sits
                            outside the envelope at LARGE n; noise hugs the
                            envelope at small n and collapses toward zero as n
                            grows. This is the plot that shows the |r|~1 cells
                            are an n=4 artifact.

Run:  cd scripts/mouse_data && conda run -n myosuite python m1_permouse_grain_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import t as tdist

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from m1_permouse_grain import ARCHS, CHUNK_METRICS, REACH_METRICS, OUT as JSON  # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL                                  # noqa: E402

ALABS = [a for _, a in ARCHS]


def save(fig, stem):
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def crit_r(n, alpha=0.05):
    """|r| that reaches p < alpha two-sided at this n."""
    n = np.asarray(n, float)
    tc = tdist.ppf(1 - alpha / 2, n - 2)
    return tc / np.sqrt(tc ** 2 + n - 2)


def grid(rows, metrics, mice):
    """(metric, mouse, arch) -> row, as dense arrays."""
    by = {(r["metric"], r["mouse"], r["arch"]): r for r in rows}
    R = np.full((len(metrics), len(mice), len(ARCHS)), np.nan)
    P = np.ones_like(R)
    N = np.full((len(metrics), len(mice)), np.nan)
    for i, (mk, _) in enumerate(metrics):
        for j, m in enumerate(mice):
            for k, (tag, _) in enumerate(ARCHS):
                g = by.get((mk, m, tag))
                if g:
                    R[i, j, k], P[i, j, k], N[i, j] = g["r"], g["p_pearson"], g["n"]
    return R, P, N


def heat_panel(ax, r, p, n, mice, title, ylab=True):
    im = ax.imshow(r, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for j in range(r.shape[0]):
        for k in range(r.shape[1]):
            if not np.isfinite(r[j, k]):
                continue
            ax.text(k, j, f"{r[j, k]:+.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(r[j, k]) > 0.55 else "#222222",
                    fontweight="bold" if p[j, k] < 0.05 else "normal")
            if p[j, k] < 0.05:
                ax.add_patch(Rectangle((k - .5, j - .5), 1, 1, fill=False,
                                       edgecolor="#111111", lw=1.6, zorder=4))
    ax.set_xticks(range(len(ALABS))); ax.set_xticklabels(ALABS, fontsize=7.5)
    ax.set_yticks(range(len(mice)))
    # n is identical across panels within a grain, so only the leftmost panel
    # carries the labels -- repeating them collides with the neighbour's cells
    ax.set_yticklabels([f"M{m}  (n={int(v)})" if np.isfinite(v) else f"M{m}"
                        for m, v in zip(mice, n)] if ylab else [], fontsize=7.5)
    ax.set_title(title, fontsize=9)
    ax.tick_params(length=0)
    return im


def heat_figure(d, mice):
    Rr, Pr, Nr = grid(d["reaches"], REACH_METRICS, mice)
    Rc, Pc, Nc = grid(d["chunks3"], CHUNK_METRICS, mice)
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.2))
    for k in range(5):
        if k < len(REACH_METRICS):
            im = heat_panel(axes[0, k], Rr[k], Pr[k], Nr[k], mice,
                            f"reaches — {REACH_METRICS[k][1]}", ylab=(k == 0))
        else:
            axes[0, k].axis("off")
    axes[0, 2].text(0.5, 0.55,
                    "the three jPCA metrics\ndo not exist at reach grain\n\n"
                    "(they need >= 3 conditions;\na single reach is one condition)",
                    ha="center", va="center", fontsize=9, color="#666666",
                    transform=axes[0, 2].transAxes)
    for k, (mk, mlab) in enumerate(CHUNK_METRICS):
        im = heat_panel(axes[1, k], Rc[k], Pc[k], Nc[k], mice,
                        f"chunks3 — {mlab}", ylab=(k == 0))
    cb = fig.colorbar(im, ax=axes, fraction=.014, pad=.012)
    cb.set_label("within-mouse Pearson r,  model vs that mouse's M1", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    nsig_r = int((Pr < 0.05).sum()); ntot_r = int(np.isfinite(Rr).sum())
    nsig_c = int((Pc < 0.05).sum()); ntot_c = int(np.isfinite(Rc).sum())
    fig.suptitle(
        "Model vs M1 within each mouse — one correlation per mouse x metric x architecture\n"
        f"boxed = p < 0.05:  {nsig_r}/{ntot_r} at reach grain, {nsig_c}/{ntot_c} at chunk "
        "grain — both at the 5% expected by chance", fontsize=12)
    save(fig, "m1_permouse_grain_heat")


def funnel_figure(d, mice):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)
    for ax, (grain, metrics, lab) in zip(
            axes, [("reaches", REACH_METRICS, "reach grain (1 point = 1 reach)"),
                   ("chunks3", CHUNK_METRICS, "chunk grain (1 point = 3 reaches)")]):
        rows = d[grain]
        nn = np.arange(4, max(r["n"] for r in rows) + 1)
        ax.plot(nn, crit_r(nn), color="#888888", lw=1.1, ls="--", zorder=2)
        ax.plot(nn, -crit_r(nn), color="#888888", lw=1.1, ls="--", zorder=2,
                label="p = 0.05 envelope")
        ax.fill_between(nn, -crit_r(nn), crit_r(nn), color="#f2f2f2", zorder=1)
        seen = set()
        for r in rows:
            m = r["mouse"]
            jit = (hash((r["metric"], r["arch"])) % 9 - 4) * 0.012 * r["n"] ** .5
            ax.scatter(r["n"] + jit, r["r"], s=26, color=MCOL[m], alpha=.8, lw=0,
                       zorder=3, label=f"M{m}" if m not in seen else None)
            seen.add(m)
        ax.axhline(0, color="#444444", lw=1, zorder=2)
        ax.set_xscale("log")
        ax.set_xticks([4, 6, 8, 10, 14, 20, 30, 50, 90])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("n points for that mouse", fontsize=9)
        ax.set_title(lab, fontsize=10)
        ax.set_ylim(-1.05, 1.05)
        ax.tick_params(labelsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--")
    axes[0].set_ylabel("within-mouse r, model vs M1", fontsize=9)
    axes[1].legend(fontsize=7, frameon=False, ncol=2, loc="lower right")
    fig.suptitle("Every test, against its own n — the large |r| live only where n is smallest\n"
                 "grey band = values indistinguishable from zero at p = 0.05 · "
                 "a real effect would sit outside the band at the RIGHT of each panel",
                 fontsize=12)
    plt.tight_layout()
    save(fig, "m1_permouse_grain_funnel")


def main():
    d = json.load(open(JSON))
    mice = sorted({r["mouse"] for r in d["chunks3"]}, key=int)
    heat_figure(d, mice)
    funnel_figure(d, mice)


if __name__ == "__main__":
    main()
