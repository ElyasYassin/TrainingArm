"""
level_story_reaches.py
======================
The level / rank argument under the per-reach-then-average estimator.

Same question as level_story.py -- do mice that are low in M1 sit low in the
networks -- but the per-mouse values now come from permouse_from_reaches.py:
each reach scored on its own, median over the mouse's reaches. That removes the
nj=2 vs nj=4 mismatch, uses every reach, and lets all 8 mice in.

Three things are produced:

  1  CONSENSUS TEST   the model side collapsed over all 80 networks first
                      (z across mice per network, then averaged), leaving one
                      test per metric. Exact permutation p over mouse orderings.
                      This is the pre-specified test; everything else is context.

  2  PER-SEED SPREAD  each network's own rho against M1, so it is visible
                      whether the consensus hides disagreement between seeds.

  3  RANK PROFILE     M1 and each architecture's consensus across the mice,
                      with rank uncertainty from a parametric bootstrap on each
                      system's per-mouse standard error -- so M1's uncertainty
                      and the models' are drawn the same way.

Two mouse sets: all 8, and the 6 with >= 8 reaches (for comparison with the
earlier analyses, where those two were forced apart by the estimator).

Outputs:
    level_story_reaches.json
    figures_mouse_ephys/level_story_reaches.png
    figures_mouse_ephys/rank_profile_reaches_{metric}.png

Run:  cd scripts/mouse_data && conda run -n myosuite python level_story_reaches.py
"""
from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)

RAW = "--raw" in sys.argv
SRC = HERE / ("permouse_from_reaches_raw.json" if RAW
              else "permouse_from_reaches.json")
SUF = "_raw" if RAW else ""
ARCHS = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRUlin", "#4fa3d1"),
         ("pure_rnn", "pureRNN", "#8c6bb1"), ("mlp", "MLP", "#d1660d")]
METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
           ("antisym", "Antisymmetry"), ("circ", "Circulation"),
           ("tangling", "Tangling")]
STAT = "median"
NBOOT = 2000
M1COL = "#111111"
MCOL = {"49": "#1f77b4", "56": "#ff7f0e", "58": "#2ca02c", "59": "#d62728",
        "97": "#9467bd", "159": "#8c564b", "164": "#e377c2", "271": "#7f7f7f"}


def exact_null(n):
    base = np.arange(1, n + 1)
    zb = (base - base.mean()) / base.std()
    return np.array([float(np.mean(zb * zb[list(p)])) for p in permutations(range(n))])


def vals(d, mice, sysk, mk, field=STAT):
    return np.array([d["levels"][m][sysk][mk][field] for m in mice], float)


def z(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def consensus(d, mice, mk, seeds):
    Z = []
    for tag, _, _ in ARCHS:
        for s in seeds:
            v = vals(d, mice, f"{tag}|{s}", mk)
            if np.isfinite(v).all() and v.std() > 1e-12:
                Z.append(z(v))
    return np.mean(Z, axis=0), len(Z)


def boot_ranks(d, mice, sysk, mk, rng):
    """Parametric bootstrap of a system's ranks from its per-mouse SEM."""
    mu = vals(d, mice, sysk, mk)
    se = vals(d, mice, sysk, mk, field="sem")
    se = np.where(np.isfinite(se), se, 0.0)
    R = np.empty((NBOOT, len(mice)))
    for b in range(NBOOT):
        R[b] = rankdata(mu + rng.normal(0, se))
    return R


def test_figure(d, results, sets):
    fig, axes = plt.subplots(len(sets), len(METRICS),
                             figsize=(4.3 * len(METRICS), 4.3 * len(sets)),
                             squeeze=False)
    for r, (sname, slab, mice) in enumerate(sets):
        for c, (mk, mlab) in enumerate(METRICS):
            ax = axes[r][c]
            res = results[f"{sname}|{mk}"]
            xr, yr = np.array(res["m1_rank"]), np.array(res["model_rank"])
            for i, m in enumerate(mice):
                ax.scatter(xr[i], yr[i], s=85, color=MCOL[m], lw=0, zorder=3)
                ax.annotate(f"M{m}", (xr[i], yr[i]), fontsize=7, xytext=(0, 9),
                            textcoords="offset points", ha="center", color="#444")
            n = len(mice)
            ax.plot([1, n], [1, n], color="#999", lw=1, ls=":", zorder=1)
            sig = res["p"] < 0.05 / len(METRICS)
            ax.set_title(f"{mlab} — {slab}\nrho={res['rho']:+.2f} · p={res['p']:.3f}"
                         + (" (survives x5)" if sig else ""),
                         fontsize=9.5, fontweight="bold" if sig else "normal")
            ax.set_xlabel("M1 rank", fontsize=8.5)
            if c == 0:
                ax.set_ylabel("consensus model rank\n(80 networks)", fontsize=8.5)
            ax.set_xlim(.4, n + .6); ax.set_ylim(.4, n + .9)
            ax.tick_params(labelsize=7.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    fig.suptitle("Level / rank argument under the per-reach-then-average estimator\n"
                 "each reach scored on its own, median over the mouse · model side "
                 "collapsed over 80 networks before testing · exact permutation p, "
                 "Bonferroni x5" + (" · NO per-unit z-score" if RAW else ""),
                 fontsize=12.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"level_story_reaches{SUF}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved level_story_reaches{SUF}.png/.svg")


def profile_figure(d, mice, mk, mlab, seeds, rng):
    m1_mu = vals(d, mice, "m1", mk)
    order = np.argsort(rankdata(m1_mu))
    labels = [f"M{mice[i]}" for i in order]
    x = np.arange(len(mice))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    ax = axes[0]
    R = boot_ranks(d, mice, "m1", mk, rng)
    ax.errorbar(x, R.mean(0)[order], yerr=R.std(0)[order], fmt="-o", color=M1COL,
                lw=2.6, ms=8, capsize=3.5, zorder=6, label="M1")
    for a, (tag, lab, col) in enumerate(ARCHS):
        S = np.array([rankdata(vals(d, mice, f"{tag}|{s}", mk)) for s in seeds])
        rho = spearmanr(rankdata(m1_mu), S.mean(0)).correlation
        ax.errorbar(x + (a - 1.5) * .08, S.mean(0)[order], yerr=S.std(0)[order],
                    fmt="-o", color=col, lw=1.3, ms=5.5, alpha=.9, capsize=2.2,
                    zorder=3, label=f"{lab}   rho={rho:+.2f}")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("rank among the mice (1 = lowest)", fontsize=9.5)
    ax.set_xlabel("mouse, ordered by M1", fontsize=9.5)
    ax.set_title("consensus ranking\nM1 bars = bootstrap from its per-mouse SEM; "
                 "model bars = spread over 20 seeds", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.set_ylim(0, len(mice) + 1.4)

    ax = axes[1]
    null = exact_null(len(mice))
    for a, (tag, lab, col) in enumerate(ARCHS):
        rhos = np.array([spearmanr(rankdata(m1_mu),
                                   rankdata(vals(d, mice, f"{tag}|{s}", mk))).correlation
                         for s in seeds])
        ps = np.array([np.mean(np.abs(null) >= abs(r) - 1e-12) for r in rhos])
        jit = np.linspace(-.2, .2, len(rhos))
        ax.scatter((a + jit)[ps >= .05], rhos[ps >= .05], s=30, color="#9aa4ae",
                   lw=0, zorder=3)
        ax.scatter((a + jit)[ps < .05], rhos[ps < .05], s=38, color=col, lw=0, zorder=4)
        ax.plot([a - .3, a + .3], [np.median(rhos)] * 2, color="#222", lw=2.4, zorder=5)
        ax.text(a, 1.06, f"{int((ps < .05).sum())}/{len(rhos)}", ha="center",
                fontsize=8.5, color=col if (ps < .05).any() else "#777")
    ax.axhline(0, color="#3a4149", lw=1.1)
    ax.set_xticks(range(len(ARCHS)))
    ax.set_xticklabels([l for _, l, _ in ARCHS], fontsize=9)
    ax.set_ylim(-1.15, 1.2)
    ax.set_ylabel("Spearman rho vs M1 across mice", fontsize=9.5)
    ax.set_title("every seed separately\ncoloured = exact permutation p < 0.05",
                 fontsize=10)
    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8)
    fig.suptitle(f"{mlab} — per-reach-then-average estimator, {len(mice)} mice",
                 fontsize=12.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"rank_profile_reaches{SUF}_{mk}.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"Saved rank_profile_reaches{SUF}_{mk}.png/.svg")


def main():
    d = json.load(open(SRC))
    seeds = d["seeds"]
    all_mice = d["mice"]
    big = [m for m in all_mice if d["n_reaches"][m] >= 8]
    nr = d["n_reaches"]
    print("all mice: " + ", ".join("M{}({})".format(m, nr[m]) for m in all_mice))
    print(">= 8 reaches: " + ", ".join("M" + m for m in big) + "\n")

    sets = [("n_all", f"all {len(all_mice)} mice", all_mice),
            ("n_big", f"{len(big)} mice with >= 8 reaches", big)]
    nulls = {len(all_mice): exact_null(len(all_mice)), len(big): exact_null(len(big))}

    results = {}
    print(f"{'set':7s}{'metric':14s}{'rho':>7}{'exact p':>10}{'nets':>7}")
    for sname, slab, mice in sets:
        for mk, mlab in METRICS:
            xc, nnet = consensus(d, mice, mk, seeds)
            y = vals(d, mice, "m1", mk)
            rho = float(spearmanr(xc, y).correlation)
            p = float(np.mean(np.abs(nulls[len(mice)]) >= abs(rho) - 1e-12))
            results[f"{sname}|{mk}"] = dict(
                rho=rho, p=p, n_mice=len(mice), n_networks=nnet, mice=mice,
                m1_rank=[float(v) for v in rankdata(y)],
                model_rank=[float(v) for v in rankdata(xc)])
            print(f"{sname:7s}{mlab:14s}{rho:+7.2f}{p:10.3f}{nnet:>7}"
                  + ("  *" if p < 0.05 else ""))

    rng = np.random.default_rng(0)
    test_figure(d, results, sets)
    for mk, mlab in METRICS:
        profile_figure(d, all_mice, mk, mlab, seeds, rng)

    json.dump(results, (HERE / f"level_story_reaches{SUF}.json").open("w"), indent=1)
    print("\nwrote level_story_reaches.json")


if __name__ == "__main__":
    main()
