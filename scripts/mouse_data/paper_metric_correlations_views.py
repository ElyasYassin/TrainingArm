"""
paper_metric_correlations_views.py
==================================
Two alternative views of the same cross-mouse rotation-metric data used by
paper_metric_correlations.py / _rgr.py (n=8 mice, reach-windowed z-scored M1).

Metric set = standard 5 + RGR as a 6th column:
    RGR (=R2_skew/R2_full), R2_skew, Antisymmetry, Complex-eig, Tangling, Circulation.

Figure 1 — distributions (histograms):
    one panel per metric; overlaid histograms of that metric across the 8 mice
    for RNN / MLP / M1. Shows the spread the cross-mouse correlations sit on.

Figure 2 — scatter:
    grid of (pair x metric) panels; per-mouse value of arch A vs arch B with a
    least-squares fit line and Pearson r / p. The direct visual of each
    correlation in the table.

RGR divides by M1 R2_full (~0.12, often <0.1) -> least stable column; its
panels are shaded grey in both figures (see [[m1-raster-alignment-artifact]]).

Run in the myosuite env:
    cd scripts/mouse_data && python paper_metric_correlations_views.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice
from arch_rotation_corr import load_models, mouse_metrics
from rotation_m1_rebuilt import m1_metrics_rebuilt
from rotation_metrics import OUT

HERE = Path(__file__).parent
EPS = 1e-6

# arch -> (label, colour); consistent across both figures
ARCHES = [("rnn", "RNN", "#2ca02c"),
          ("mlp", "MLP", "#ff7f0e"),
          ("m1",  "M1",  "#1f77b4")]
# pair -> (a, b, label, colour) for the scatter rows
PAIRS = [("rnn", "mlp", "RNN-MLP", "#2ca02c"),
         ("mlp", "m1",  "MLP-M1",  "#ff7f0e"),
         ("rnn", "m1",  "RNN-M1",  "#1f77b4")]
# RGR first so the unstable column is easy to shade; rest = standard 5
METRICS = [("rgr",      "RGR",          True),
           ("r2_skew",  "R2_skew",      False),
           ("antisym",  "Antisymmetry", False),
           ("eigscore", "Complex-eig",  False),
           ("tangling", "Tangling",     False),
           ("circ",     "Circulation",  False)]


def add_rgr(met):
    if met is None:
        return None
    sk, fl = met.get("r2_skew", np.nan), met.get("r2_full", np.nan)
    met = dict(met)
    met["rgr"] = sk / fl if (np.isfinite(fl) and fl > EPS) else np.nan
    return met


def collect_rows():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    rows = []
    for m in sorted(by_mouse, key=int):
        res = mouse_metrics(by_mouse[m], scaler, models)
        if res is None or res["rnn"] is None or res["mlp"] is None:
            continue
        m1, _ = m1_metrics_rebuilt(m, list(by_mouse[m].keys()))
        if m1 is None:
            continue
        rows.append({"mouse": m,
                     "rnn": add_rgr(res["rnn"]),
                     "mlp": add_rgr(res["mlp"]),
                     "m1":  add_rgr(m1)})
    print(f"{len(rows)} mice usable")
    return rows


def vals(rows, arch, key):
    return np.array([r[arch][key] for r in rows], float)


# ── Figure 1: metric value (y) vs architecture (x), one panel per metric ─────
def fig_histograms(rows):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    xpos = np.arange(len(ARCHES))
    for ax, (key, label, unstable) in zip(axes, METRICS):
        for x, (a, alab, col) in zip(xpos, ARCHES):
            v = vals(rows, a, key)
            v = v[np.isfinite(v)]
            jit = (rng.random(v.size) - 0.5) * 0.22       # spread points in x
            ax.scatter(np.full_like(v, x) + jit, v, s=45, color=col,
                       alpha=0.85, zorder=3)
            ax.hlines(v.mean(), x - 0.28, x + 0.28, color="0.15", lw=2,
                      zorder=4)                            # mean bar
        if unstable:
            ax.set_facecolor("0.92")
        ax.set_title(label, fontsize=11)
        ax.set_xticks(xpos)
        ax.set_xticklabels([alab for _, alab, _ in ARCHES], fontsize=10)
        ax.set_xlim(-0.5, len(ARCHES) - 0.5)
        ax.set_ylabel("metric value", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2, ls="--")
    fig.suptitle("Rotation metric value by architecture — each point one mouse, "
                 f"black bar = mean (n={len(rows)} mice; shaded = RGR)",
                 fontsize=13)
    plt.tight_layout()
    out = OUT / "paper_metric_hist_distributions.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out}")


# ── Figure 2: per-(pair, metric) scatter across mice ─────────────────────────
def fig_scatter(rows):
    nP, nM = len(PAIRS), len(METRICS)
    fig, axes = plt.subplots(nP, nM, figsize=(3.0 * nM, 3.0 * nP))
    ids = [r["mouse"] for r in rows]
    for i, (a, b, pname, pcol) in enumerate(PAIRS):
        for j, (key, label, unstable) in enumerate(METRICS):
            ax = axes[i, j]
            xa, yb = vals(rows, a, key), vals(rows, b, key)
            ok = np.isfinite(xa) & np.isfinite(yb)
            xa, yb = xa[ok], yb[ok]
            ax.scatter(xa, yb, s=45, color=pcol, zorder=3)
            r = p = np.nan
            if ok.sum() >= 3:
                r, p = pearsonr(xa, yb)
                sl, ic = np.polyfit(xa, yb, 1)
                xs = np.array([xa.min(), xa.max()])
                ax.plot(xs, sl * xs + ic, color="crimson", lw=1.2, zorder=2)
            if unstable:
                ax.set_facecolor("0.92")
            star = "*" if np.isfinite(p) and p < 0.05 else ""
            ax.set_title(f"r={r:+.2f}{star} (p={p:.3f})", fontsize=8.5)
            if i == 0:
                ax.annotate(label, xy=(0.5, 1.28), xycoords="axes fraction",
                            ha="center", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{pname}\n{b.upper()}", fontsize=9)
            else:
                ax.set_ylabel(b.upper(), fontsize=8)
            ax.set_xlabel(a.upper(), fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2, ls="--")
            ax.tick_params(labelsize=7)
    fig.suptitle("Cross-mouse scatter per pair x metric — x=first arch, y=second "
                 f"arch (n={len(rows)} mice; shaded = unstable RGR;  * p<0.05)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    out = OUT / "paper_metric_scatter_pairs.png"
    plt.savefig(out, dpi=180, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out}")


# ── Figure 3: one panel per metric, bars = the 3 relationships ───────────────
def fig_corr_bars(rows):
    x = np.arange(len(PAIRS))
    pcols = [col for _, _, _, col in PAIRS]
    names = [name for _, _, name, _ in PAIRS]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, (key, label, unstable) in zip(axes, METRICS):
        rs, stars = [], []
        for a, b, _, _ in PAIRS:
            xa, yb = vals(rows, a, key), vals(rows, b, key)
            ok = np.isfinite(xa) & np.isfinite(yb)
            r, p = (pearsonr(xa[ok], yb[ok]) if ok.sum() >= 3 else (np.nan, np.nan))
            rs.append(r); stars.append("*" if np.isfinite(p) and p < 0.05 else "")
        ax.bar(x, rs, 0.6, color=pcols, zorder=3)
        for xv, rv, s in zip(x, rs, stars):
            if s:
                ax.text(xv, rv + (0.04 if rv >= 0 else -0.10), s,
                        ha="center", fontsize=14)
        if unstable:
            ax.set_facecolor("0.92")
        ax.axhline(0, color="gray", lw=0.9)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.set_ylabel("Cross-mouse Pearson r", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, ls="--")
    fig.suptitle(f"Cross-mouse correlation per metric, by relationship "
                 f"(n={len(rows)} mice;  * p<0.05)", fontsize=13)
    plt.tight_layout()
    out = OUT / "paper_metric_corr_by_relationship.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out}")


def main():
    OUT.mkdir(exist_ok=True)
    rows = collect_rows()
    if len(rows) < 3:
        print("Not enough mice."); return
    fig_histograms(rows)
    fig_scatter(rows)
    fig_corr_bars(rows)


if __name__ == "__main__":
    main()
