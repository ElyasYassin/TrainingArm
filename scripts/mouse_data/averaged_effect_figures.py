"""
averaged_effect_figures.py
==========================
report_effect_sizes, rebuilt on the averaged per-mouse estimator.

How a mouse's metric is estimated changes the answer. Three options were
compared in permouse_estimator_compare.py:

  best8     pass every reach and let _select_best keep the 8 most rotational --
            run SEPARATELY per system, so M1 and the network are scored on
            different reaches. This is the original all8 scheme.
  draw      one random 8-reach subset, identical across systems; summarise by
            the median of the per-draw correlations. (seed_correlation.py)
  average   the same subsets, but AVERAGE the metric over draws into one
            less-noisy value per mouse, then take a single correlation.

Averaging wins: it removes the per-system selection, and it cuts the measurement
noise that otherwise attenuates r by regression dilution. On R2_skew it raises
the recurrent correlations by about +0.22 over best8 and restores a monotone
recurrence ordering.

These figures use `average` for the schemes that have a draw dimension
(per-mouse, extremes). chunks8 and chunks5 are deterministic groups with no
subsets to average, so they are unchanged and are regenerated only so the set
matches.

Outputs:
    averaged_effects.json
    figures_mouse_ephys/report_effect_sizes_{scheme}_avg.png / .svg

Run:  cd scripts/mouse_data && python averaged_effect_figures.py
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
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, ttest_1samp, t as tdist

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
PKL = HERE / "granularity_full.pkl"

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
SIGNALS = [("feedback", "feedback (input)", "#6f7883"),
           ("muscle", "muscle (output)", "#aab1b9")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
SCHEMES = ["extremes", "per-mouse", "chunks8", "chunks5"]
GREY = "#9aa2ab"
ALPHA = 0.05
OUT = HERE / "averaged_effects.json"


def fisher(r, n):
    if n < 4 or not np.isfinite(r) or abs(r) >= 1:
        return np.nan, np.nan
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def averaged_per_mouse(draws):
    """mean metric per mouse per system across the cached draws."""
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


def series(store, scheme, mk):
    """(x_by_system, y_m1, n) for one metric under the averaged estimator."""
    s = store[scheme]
    if s["kind"] == "chunks":
        rows = s["rows"]
        y = np.array([r["vals"]["m1"][mk] for r in rows], float)
        xs = {k: np.array([r["vals"][k][mk] for r in rows], float)
              for k in rows[0]["vals"] if k != "m1"}
        return xs, y
    avg = averaged_per_mouse(s["draws"])
    ms = sorted(avg, key=lambda m: avg[m]["m1"][mk])
    if scheme == "extremes":
        ms = ms[:2] + ms[-2:]
    y = np.array([avg[m]["m1"][mk] for m in ms], float)
    xs = {k: np.array([avg[m][k][mk] for m in ms], float)
          for k in avg[ms[0]] if k != "m1"}
    return xs, y


def summarise(store):
    res = {}
    for scheme in SCHEMES:
        res[scheme] = {}
        n_pts = None
        for mk, mlab in METRICS:
            xs, y = series(store, scheme, mk)
            n_pts = len(y)
            for tag, lab, _ in ARCH:
                v = []
                for s in SEEDS:
                    x = xs.get(f"{tag}|{s}")
                    if x is None:
                        continue
                    g = np.isfinite(x) & np.isfinite(y)
                    if g.sum() >= 4:
                        v.append(pearsonr(x[g], y[g])[0])
                v = np.array(v, float); v = v[np.isfinite(v)]
                if v.size < 3:
                    continue
                m, sd = v.mean(), v.std(ddof=1)
                h = tdist.ppf(0.975, v.size - 1) * sd / np.sqrt(v.size)
                res[scheme][f"{mlab}|{lab}"] = {
                    "mean": float(m), "lo": float(m - h), "hi": float(m + h),
                    "p": float(ttest_1samp(v, 0.0)[1]), "n": int(v.size)}
            for skey, slab, _ in SIGNALS:
                x = xs.get(skey)
                if x is None:
                    continue
                g = np.isfinite(x) & np.isfinite(y)
                if g.sum() < 4:
                    continue
                r, p = pearsonr(x[g], y[g])
                lo, hi = fisher(r, int(g.sum()))
                res[scheme][f"{mlab}|{slab}"] = {
                    "mean": float(r), "lo": lo, "hi": hi, "p": float(p),
                    "n": int(g.sum())}
        res[scheme]["_n_points"] = n_pts
    return res


def figure(scheme, res, n_points):
    fig, axs = plt.subplots(1, 2, figsize=(14.2, 5.4),
                            gridspec_kw={"width_ratios": [1.15, 1.0]})
    ROW, GAP = 1.0, 1.0

    def panel(ax, entries, title):
        lo = hi = 0.0
        ticks, labels, seps, y = [], [], [], 0.0
        for mk, mlab in METRICS:
            ys = []
            for lab, col, marker in entries:
                rec = res.get(f"{mlab}|{lab}")
                if rec is None:
                    ys.append(y); y += ROW; continue
                m, a, b = rec["mean"], rec["lo"], rec["hi"]
                sg = rec["p"] < ALPHA
                c = col if sg else GREY
                if np.isfinite(a) and np.isfinite(b):
                    lo, hi = min(lo, a), max(hi, b)
                    ax.plot([a, b], [y, y], "-", color=c, lw=2.0, alpha=.85,
                            zorder=3, solid_capstyle="butt")
                    for e in (a, b):
                        ax.plot([e, e], [y - .17, y + .17], "-", color=c, lw=1.4)
                ax.scatter([m], [y], s=58, zorder=5, marker=marker,
                           facecolor=c if sg else "white", edgecolor=c, linewidth=1.6)
                tip = b if (m >= 0 and np.isfinite(b)) else (a if np.isfinite(a) else m)
                ax.annotate(f"{m:+.2f}", (tip + (0.02 if m >= 0 else -0.02), y),
                            ha="left" if m >= 0 else "right", va="center",
                            fontsize=8.4, color=c,
                            fontweight="bold" if sg else "normal")
                ys.append(y); y += ROW
            ticks.append(float(np.mean(ys))); labels.append(mlab)
            seps.append(y + GAP / 2 - ROW / 2); y += GAP
        seps.pop()
        for s in seps:
            ax.axhline(s, color="#dfe3e8", lw=1.0, zorder=0)
        ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=10.5,
                                                 fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.invert_yaxis(); ax.grid(alpha=.22, axis="x"); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=11.5, loc="left", pad=10)
        ax.set_xlabel("mean r vs M1   (95% CI)", fontsize=10)
        return lo, hi

    l1, h1 = panel(axs[0], [(l, c, "o") for _, l, c in ARCH],
                   "A   Every metric x architecture")
    l2, h2 = panel(axs[1], [(l, c, "s") for _, l, c in SIGNALS]
                   + [(l, c, "o") for _, l, c in ARCH],
                   "B   Networks vs the signals they map between")
    for ax in axs:
        ax.set_xlim(min(l1, l2) - 0.14, max(h1, h2) + 0.16)

    h = [Line2D([], [], marker="o", ls="none", ms=8, color=c, markeredgecolor=c,
                label=l) for _, l, c in ARCH]
    h += [Line2D([], [], marker="s", ls="none", ms=8, color=c, markeredgecolor=c,
                 label=l) for _, l, c in SIGNALS]
    h += [Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="white",
                 color=GREY, markeredgecolor=GREY, label="not significant")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=3, frameon=False, fontsize=9.5)
    est = ("metric averaged over 25 reach subsets per mouse"
           if scheme in ("per-mouse", "extremes")
           else "deterministic chunks - no subsets to average")
    warn = ("  |  CAUTION: mice picked by M1 value - |r| inflated"
            if scheme == "extremes" else "")
    fig.text(0.5, -0.155, est + warn + "   |   8 mice, v2 keep reaches",
             ha="center", fontsize=9, color="#5a646e")
    fig.suptitle("How much does each rotation metric correlate with M1?"
                 f"     sampling: {scheme}  ({n_points} points, averaged estimator)",
                 fontsize=13.5, y=1.02)
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"report_effect_sizes_{scheme}_avg.{ext}",
                    dpi=165 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report_effect_sizes_{scheme}_avg")


def main():
    if not PKL.exists():
        raise SystemExit("granularity_full.pkl not found")
    store = pickle.load(open(PKL, "rb"))
    res = summarise(store)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}\n")
    for scheme in SCHEMES:
        n = res[scheme]["_n_points"]
        print(f"{'='*78}\n{scheme}  ({n} points)\n{'='*78}")
        print(f"  {'metric':13s}{'system':18s}{'r':>8}{'95% CI':>19}{'p':>9}")
        for mk, mlab in METRICS:
            for lab in [l for _, l, _ in ARCH] + [l for _, l, _ in SIGNALS]:
                rec = res[scheme].get(f"{mlab}|{lab}")
                if rec is None:
                    continue
                print(f"  {mlab:13s}{lab:18s}{rec['mean']:+8.3f}"
                      f"   [{rec['lo']:+.2f}, {rec['hi']:+.2f}]{rec['p']:9.4f}"
                      + (" *" if rec["p"] < ALPHA else ""))
        figure(scheme, res[scheme], n)
        print()


if __name__ == "__main__":
    main()
