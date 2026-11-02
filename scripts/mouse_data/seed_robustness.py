"""
seed_robustness.py
==================
Three checks on the ACROSS-MOUSE per-seed correlation (the 20-panel figures from
per_seed_figures.py), all kept seed by seed rather than averaged.

  1  JACKKNIFE      every seed's r recomputed with one mouse held out, for all 8
                    mice in turn. A correlation over 8 points can be created or
                    destroyed by a single animal, and in those scatters M159 and
                    M97 sit alone at the top right while the other six cluster.
                    If the effect is real, dropping any one mouse leaves it; if
                    it is leverage, one column collapses.

  2  FIT-QUALITY    r2_skew is the fraction of a reach's dynamics explained by a
     PARTIAL        SKEW-symmetric fit. A system whose dynamics are simply more
                    linearly predictable scores higher on it for reasons that
                    have nothing to do with rotation. So: partial out r2_full
                    (the unconstrained fit) from BOTH sides and see what is left.

  3  RANK / LEVEL   the level argument, done per seed: Spearman over the 8 mice
                    with an EXACT permutation p (the n=8 null is enumerated once
                    over all 40320 orderings and reused). Plus a consensus view
                    -- each mouse's mean rank across the 20 seeds against its M1
                    rank, which averages away seed noise on the model side.

Values are the averaged per-mouse estimator (metric averaged over the 25 reach
subsets), the same one per_seed_figures.py plots.

Outputs (figures_mouse_ephys/):
    seed_jackknife_{metric}.png
    seed_partial_r2skew.png
    seed_rank_levels_{metric}.png
    seed_robustness.json

Run:  cd scripts/mouse_data && conda run -n myosuite python seed_robustness.py
"""
from __future__ import annotations

import json
import pickle
from itertools import permutations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr, rankdata

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
GREY = "#9aa2ab"


def averaged(draws, keys):
    """{mouse: {system: {metric: mean over draws}}}"""
    mice = sorted({m for d in draws for m in d}, key=int)
    out = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        if not present:
            continue
        out[m] = {s: {k: float(np.nanmean([p[s][k] for p in present if k in p[s]]))
                      for k in keys}
                  for s in present[0]}
    return out


def series(avg, mk, tag, seed, mice=None):
    ms = mice or sorted(avg, key=int)
    key = f"{tag}|{seed}"
    keep = [m for m in ms if key in avg[m] and "m1" in avg[m]]
    x = np.array([avg[m][key][mk] for m in keep], float)
    y = np.array([avg[m]["m1"][mk] for m in keep], float)
    g = np.isfinite(x) & np.isfinite(y)
    return x[g], y[g], [m for m, ok in zip(keep, g) if ok]


def exact_null_n8():
    """All 40320 Spearman rho values for n=8, computed once."""
    base = np.arange(1, 9)
    zb = (base - base.mean()) / base.std()
    out = np.empty(40320)
    for i, p in enumerate(permutations(range(8))):
        zp = zb[list(p)]
        out[i] = float(np.mean(zb * zp))
    return out


def partial_r(x, y, cx, cy):
    """r(x, y | cx, cy) -- residualise both sides on both covariates."""
    C = np.column_stack([cx, cy, np.ones_like(cx)])
    rx = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
    ry = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
    return float(pearsonr(rx, ry)[0])


# ----------------------------------------------------------------- 1. jackknife
def jackknife_figure(avg, mk, mlab, store):
    mice = sorted(avg, key=int)
    fig, axes = plt.subplots(1, len(ARCH), figsize=(5.4 * len(ARCH), 5.2), sharey=True)
    for a, (tag, lab, col) in enumerate(ARCH):
        ax = axes[a]
        cols, labels = [], []
        full = []
        for s in SEEDS:
            x, y, _ = series(avg, mk, tag, s)
            if x.size >= 4:
                full.append(pearsonr(x, y)[0])
        cols.append(np.array(full)); labels.append("all 8")
        for drop in mice:
            rs = []
            for s in SEEDS:
                keep = [m for m in mice if m != drop]
                x, y, _ = series(avg, mk, tag, s, mice=keep)
                if x.size >= 4:
                    rs.append(pearsonr(x, y)[0])
            cols.append(np.array(rs)); labels.append(f"–M{drop}")
        for i, v in enumerate(cols):
            jit = np.linspace(-.17, .17, len(v))
            c = col if i == 0 else GREY
            ax.scatter(i + jit, v, s=26, color=c, alpha=.8, lw=0, zorder=3)
            ax.plot([i - .3, i + .3], [v.mean()] * 2, color="#222222", lw=2.2, zorder=5)
            ax.text(i, 1.06, f"{int((v > 0).sum())}/{len(v)}", ha="center",
                    fontsize=7, color="#555555")
        ax.axhline(0, color="#3a4149", lw=1.1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8, rotation=45)
        ax.set_ylim(-1.15, 1.15)
        ax.set_title(lab, fontsize=10.5, color=col)
        ax.grid(alpha=.2, axis="y", ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        store[f"jack|{mk}|{tag}"] = {l: [float(z) for z in v]
                                     for l, v in zip(labels, cols)}
    axes[0].set_ylabel("r vs M1 across mice (one dot = one seed)", fontsize=9)
    fig.suptitle(f"{mlab} — leave-one-mouse-out, every seed\n"
                 "first column uses all 8 mice; each later column drops that mouse · "
                 "bar = mean over 20 seeds · x/20 = seeds with r > 0", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"seed_jackknife_{mk}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved seed_jackknife_{mk}.png/.svg")


# ------------------------------------------------------------------- 2. partial
def partial_figure(rs_avg, store):
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    mice = sorted(rs_avg, key=int)
    for a, (tag, lab, col) in enumerate(ARCH):
        raw, par = [], []
        for s in SEEDS:
            key = f"{tag}|{s}"
            keep = [m for m in mice if key in rs_avg[m]]
            x = np.array([rs_avg[m][key]["skew"] for m in keep])
            y = np.array([rs_avg[m]["m1"]["skew"] for m in keep])
            cx = np.array([rs_avg[m][key]["full"] for m in keep])
            cy = np.array([rs_avg[m]["m1"]["full"] for m in keep])
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(cx) & np.isfinite(cy)
            if ok.sum() < 6:
                continue
            raw.append(pearsonr(x[ok], y[ok])[0])
            par.append(partial_r(x[ok], y[ok], cx[ok], cy[ok]))
        raw, par = np.array(raw), np.array(par)
        store[f"partial|{tag}"] = dict(raw=[float(v) for v in raw],
                                       partial=[float(v) for v in par])
        for i, (v, lb) in enumerate([(raw, "raw"), (par, "partial")]):
            xpos = a + (0 if i == 0 else .34)
            jit = np.linspace(-.1, .1, len(v))
            ax.scatter(xpos + jit, v, s=34, color=col, alpha=.5 if i else .85, lw=0,
                       zorder=3, marker="o" if i == 0 else "^")
            ax.plot([xpos - .14, xpos + .14], [v.mean()] * 2, color="#222222",
                    lw=2.4, zorder=5)
            ax.text(xpos, 1.04, f"{v.mean():+.2f}\n{int((v > 0).sum())}/{len(v)}",
                    ha="center", fontsize=8, color=col)
    ax.axhline(0, color="#3a4149", lw=1.2)
    ax.set_xticks([a + .17 for a in range(len(ARCH))])
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=10)
    ax.set_ylim(-1.15, 1.2)
    ax.set_ylabel("r vs M1 across mice", fontsize=10)
    ax.set_title("R2_skew — before and after partialling out fit quality (r2_full)\n"
                 "circles = raw r, triangles = partial r · one point per seed · "
                 "bar = mean over 20 seeds", fontsize=11.5)
    ax.grid(alpha=.2, axis="y", ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"seed_partial_r2skew.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved seed_partial_r2skew.png/.svg")


# --------------------------------------------------------------- 3. rank/level
def rank_figure(avg, mk, mlab, null, store):
    mice = sorted(avg, key=int)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # (a) per-seed Spearman with exact permutation p
    ax = axes[0]
    for a, (tag, lab, col) in enumerate(ARCH):
        rhos, ps = [], []
        for s in SEEDS:
            x, y, _ = series(avg, mk, tag, s)
            if x.size < 4:
                continue
            rho = float(spearmanr(x, y).correlation)
            rhos.append(rho)
            ps.append(float(np.mean(np.abs(null) >= abs(rho) - 1e-12)))
        rhos, ps = np.array(rhos), np.array(ps)
        store[f"rank|{mk}|{tag}"] = dict(rho=[float(v) for v in rhos],
                                         p=[float(v) for v in ps])
        sig = ps < 0.05
        jit = np.linspace(-.18, .18, len(rhos))
        ax.scatter((a + jit)[~sig], rhos[~sig], s=32, color=GREY, lw=0, zorder=3)
        ax.scatter((a + jit)[sig], rhos[sig], s=40, color=col, lw=0, zorder=4)
        ax.plot([a - .3, a + .3], [np.median(rhos)] * 2, color="#222222", lw=2.4, zorder=5)
        ax.text(a, 1.06, f"{int(sig.sum())}/{len(rhos)} sig", ha="center",
                fontsize=8.5, color=col if sig.sum() else "#777777")
    ax.axhline(0, color="#3a4149", lw=1.1)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=10)
    ax.set_ylim(-1.15, 1.2)
    ax.set_ylabel("Spearman rho over the 8 mice", fontsize=9.5)
    ax.set_title("rank agreement with M1, per seed\ncoloured = exact permutation p < 0.05",
                 fontsize=10.5)

    # (b) consensus: mean model rank across seeds vs M1 rank
    ax = axes[1]
    m1v = np.array([avg[m]["m1"][mk] for m in mice], float)
    m1r = rankdata(m1v)
    for a, (tag, lab, col) in enumerate(ARCH):
        R = []
        for s in SEEDS:
            key = f"{tag}|{s}"
            v = np.array([avg[m][key][mk] if key in avg[m] else np.nan for m in mice])
            if np.isfinite(v).sum() == len(mice):
                R.append(rankdata(v))
        R = np.array(R)
        mean_rank = R.mean(0)
        sd_rank = R.std(0)
        ax.errorbar(m1r + (a - 1) * .08, mean_rank, yerr=sd_rank, fmt="o", ms=7,
                    color=col, alpha=.85, lw=1.1, capsize=2.5, zorder=3,
                    label=f"{lab}  rho={spearmanr(m1r, mean_rank).correlation:+.2f}")
        store[f"consensus|{mk}|{tag}"] = dict(
            mice=mice, m1_rank=[float(v) for v in m1r],
            mean_model_rank=[float(v) for v in mean_rank],
            sd=[float(v) for v in sd_rank],
            rho=float(spearmanr(m1r, mean_rank).correlation))
    for i, m in enumerate(mice):
        ax.annotate(f"M{m}", (m1r[i], 8.6), fontsize=7.5, ha="center", color="#555555")
    ax.plot([1, 8], [1, 8], color="#999999", lw=1, ls=":", zorder=1)
    ax.set_xlabel("M1 rank (1 = lowest)", fontsize=9.5)
    ax.set_ylabel("mean model rank over 20 seeds (+/- sd)", fontsize=9.5)
    ax.set_title("consensus ranking — seed noise averaged out", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_ylim(0, 9.2)
    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8)
    fig.suptitle(f"{mlab} — the level / rank argument, seed by seed", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"seed_rank_levels_{mk}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved seed_rank_levels_{mk}.png/.svg")


def main():
    store = {}
    avg = averaged(pickle.load(open(HERE / "granularity_full.pkl", "rb"))
                   ["per-mouse"]["draws"], [mk for mk, _ in METRICS])
    rs_avg = averaged(pickle.load(open(HERE / "rotation_strength_points.pkl", "rb"))
                      ["per-mouse"]["draws"], ["skew", "full"])
    print(f"{len(avg)} mice, {len(SEEDS)} seeds")
    print("enumerating the exact n=8 Spearman null (40320 orderings) ...")
    null = exact_null_n8()

    for mk, mlab in METRICS:
        jackknife_figure(avg, mk, mlab, store)
        rank_figure(avg, mk, mlab, null, store)
    partial_figure(rs_avg, store)

    # console summary of what moved
    print("\n=== jackknife: mean r over seeds, all 8 vs worst single drop ===")
    for mk, mlab in METRICS:
        for tag, lab, _ in ARCH:
            d = store[f"jack|{mk}|{tag}"]
            base = np.mean(d["all 8"])
            drops = {k: np.mean(v) for k, v in d.items() if k != "all 8"}
            worst = min(drops, key=lambda k: drops[k])
            print(f"  {mlab:12s}{lab:14s} all8={base:+.3f}   "
                  f"worst {worst}={drops[worst]:+.3f}   shift {drops[worst]-base:+.3f}")
    print("\n=== partial: raw -> partial (mean over seeds) ===")
    for tag, lab, _ in ARCH:
        d = store[f"partial|{tag}"]
        print(f"  {lab:14s} raw={np.mean(d['raw']):+.3f}  "
              f"partial={np.mean(d['partial']):+.3f}  "
              f"{int(np.sum(np.array(d['partial']) > 0))}/{len(d['partial'])} still > 0")

    json.dump(store, (HERE / "seed_robustness.json").open("w"), indent=1)
    print("\nwrote seed_robustness.json")


if __name__ == "__main__":
    main()
