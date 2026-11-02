"""
level_story.py
==============
The level / rank argument, done once and properly.

The claim under test: mice that are low in a rotation metric in M1 are also low
in the networks. Not "reaches covary" -- just "the animals order the same way".

Everything before this ran the test 180 times (3 metrics x 3 architectures x 20
seeds) and reported how many landed. That cannot distinguish a real ordering
from the best of 180 looks. Here the model side is collapsed FIRST, before any
test is run:

    consensus level = mean over all 60 networks of that network's z-scored
                      per-mouse values (z across mice, so every network
                      contributes its ordering, not its scale)

which leaves exactly ONE test per metric. Three metrics, Bonferroni x3.

Two mouse sets, both reported:

  n=8   every mouse in the cache. M159 contributes 3 reaches and M164 seven, so
        analyse_data fits them with nj=2 while the other six get nj=4 -- they
        are measured with a different estimator than the mice they are ranked
        against.
  n=6   only mice with >= 8 reaches, so all eight matched draws exist and every
        mouse is measured identically. Less power, but a fair comparison.

And for R2_skew, a fit-quality-corrected version: per-mouse r2_skew residualised
on r2_full within each system before ranking, because the raw R2_skew ordering
was shown to be fit quality (seed_robustness.py: partial flips the sign).

p values are exact permutation over all orderings of the mice (8! and 6!).

Outputs:
    level_story.json
    figures_mouse_ephys/level_story.png

Run:  cd scripts/mouse_data && conda run -n myosuite python level_story.py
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
from scipy.stats import spearmanr, rankdata

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear"), ("pure_rnn", "vanilla RNN"),
        ("mlp", "feedforward")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
BIG_MICE_MIN = 8            # reaches needed for the matched 8-reach draw
MCOL = {"49": "#1f77b4", "56": "#ff7f0e", "58": "#2ca02c", "59": "#d62728",
        "97": "#9467bd", "159": "#8c564b", "164": "#e377c2", "271": "#7f7f7f"}


def averaged(draws, keys):
    mice = sorted({m for d in draws for m in d}, key=int)
    out = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        out[m] = {s: {k: float(np.nanmean([p[s][k] for p in present if k in p[s]]))
                      for k in keys} for s in present[0]}
    return out


def exact_null(n):
    """All Spearman rho under permutation for this n, computed once."""
    base = np.arange(1, n + 1)
    zb = (base - base.mean()) / base.std()
    return np.array([float(np.mean(zb * zb[list(p)])) for p in permutations(range(n))])


def perm_p(rho, null):
    return float(np.mean(np.abs(null) >= abs(rho) - 1e-12))


def consensus(avg, mice, mk, resid_on=None):
    """Mean z-scored per-mouse level over all 60 networks."""
    Z = []
    for tag, _ in ARCH:
        for s in SEEDS:
            key = f"{tag}|{s}"
            v = np.array([avg[m][key][mk] if key in avg[m] else np.nan for m in mice])
            if resid_on is not None:
                c = np.array([avg[m][key][resid_on] if key in avg[m] else np.nan
                              for m in mice])
                ok = np.isfinite(v) & np.isfinite(c)
                if ok.sum() < len(mice):
                    continue
                A = np.column_stack([c, np.ones_like(c)])
                v = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
            if not np.isfinite(v).all() or v.std() < 1e-12:
                continue
            Z.append((v - v.mean()) / v.std())
    return np.mean(Z, axis=0), len(Z)


def m1_level(avg, mice, mk, resid_on=None):
    v = np.array([avg[m]["m1"][mk] for m in mice], float)
    if resid_on is None:
        return v
    c = np.array([avg[m]["m1"][resid_on] for m in mice], float)
    A = np.column_stack([c, np.ones_like(c)])
    return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]


def run(avg, mice, null, mk, resid_on=None):
    x, n_nets = consensus(avg, mice, mk, resid_on)
    y = m1_level(avg, mice, mk, resid_on)
    rho = float(spearmanr(x, y).correlation)
    return dict(rho=rho, p=perm_p(rho, null), n_mice=len(mice), n_networks=n_nets,
                mice=mice, model_z=[float(v) for v in x],
                m1_rank=[float(v) for v in rankdata(y)],
                model_rank=[float(v) for v in rankdata(x)])


def figure(results, sets):
    fig, axes = plt.subplots(len(sets), len(METRICS),
                             figsize=(4.6 * len(METRICS), 4.5 * len(sets)),
                             squeeze=False)
    for r, (sname, slabel) in enumerate(sets):
        for c, (mk, mlab) in enumerate(METRICS):
            ax = axes[r][c]
            res = results[f"{sname}|{mk}"]
            mice = res["mice"]
            xr, yr = np.array(res["model_rank"]), np.array(res["m1_rank"])
            for i, m in enumerate(mice):
                ax.scatter(yr[i], xr[i], s=90, color=MCOL[m], lw=0, zorder=3)
                ax.annotate(f"M{m}", (yr[i], xr[i]), fontsize=7,
                            xytext=(0, 9), textcoords="offset points",
                            ha="center", color="#444444")
            n = len(mice)
            ax.plot([1, n], [1, n], color="#999999", lw=1, ls=":", zorder=1)
            sig = res["p"] < 0.05 / len(METRICS)
            ax.set_title(f"{mlab} — {slabel}\nrho={res['rho']:+.2f} · "
                         f"exact p={res['p']:.3f}"
                         f"{' (survives x3)' if sig else ''}",
                         fontsize=10, fontweight="bold" if sig else "normal")
            ax.set_xlabel("M1 rank (1 = lowest)", fontsize=8.5)
            if c == 0:
                ax.set_ylabel("consensus model rank\n(60 networks)", fontsize=8.5)
            ax.set_xlim(.4, n + .6); ax.set_ylim(.4, n + .9)
            ax.tick_params(labelsize=7.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    fig.suptitle("Does M1 order the mice the way the networks do?\n"
                 "model side collapsed over all 60 networks BEFORE testing — "
                 "one test per metric, exact permutation p, Bonferroni x3",
                 fontsize=12.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"level_story.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved level_story.png/.svg")


def main():
    store = pickle.load(open(HERE / "granularity_full.pkl", "rb"))["per-mouse"]["draws"]
    avg = averaged(store, [mk for mk, _ in METRICS])
    rs = averaged(pickle.load(open(HERE / "rotation_strength_points.pkl", "rb"))
                  ["per-mouse"]["draws"], ["skew", "full"])
    all_mice = sorted(avg, key=int)

    # how many reaches each mouse actually contributed
    n_reach = {m: max(len([d for d in store if m in d]), 0) for m in all_mice}
    counts = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    from reach_quality import keep_gids
    keep = keep_gids("v2")
    nk = {m: len([g for g in counts[m] if g in keep]) for m in all_mice}
    print("reaches passing v2 per mouse:", {f"M{m}": nk[m] for m in all_mice})
    big = [m for m in all_mice if nk[m] >= BIG_MICE_MIN]
    print(f"comparable-measurement set (>= {BIG_MICE_MIN} reaches): "
          f"{[f'M{m}' for m in big]}\n")

    nulls = {len(all_mice): exact_null(len(all_mice)), len(big): exact_null(len(big))}
    sets = [("n8", f"all {len(all_mice)} mice"),
            ("n6", f"{len(big)} mice with >= {BIG_MICE_MIN} reaches")]

    results = {}
    print(f"{'set':6s}{'metric':13s}{'rho':>7}{'exact p':>10}{'nets':>7}")
    for sname, mice in (("n8", all_mice), ("n6", big)):
        for mk, mlab in METRICS:
            res = run(avg, mice, nulls[len(mice)], mk)
            results[f"{sname}|{mk}"] = res
            flag = "*" if res["p"] < 0.05 else " "
            bon = "**" if res["p"] < 0.05 / len(METRICS) else ""
            print(f"{sname:6s}{mlab:13s}{res['rho']:+7.2f}{res['p']:10.3f}"
                  f"{res['n_networks']:>7}{flag}{bon}")

    print("\nfit-quality-corrected R2_skew (r2_skew residualised on r2_full, both sides)")
    for sname, mice in (("n8", all_mice), ("n6", big)):
        res = run(rs, mice, nulls[len(mice)], "skew", resid_on="full")
        results[f"{sname}|r2_skew_resid"] = res
        print(f"{sname:6s}{'R2_skew|full':13s}{res['rho']:+7.2f}{res['p']:10.3f}"
              f"{res['n_networks']:>7}")

    figure(results, sets)
    json.dump(results, (HERE / "level_story.json").open("w"), indent=1)
    print("\nwrote level_story.json")


if __name__ == "__main__":
    main()
