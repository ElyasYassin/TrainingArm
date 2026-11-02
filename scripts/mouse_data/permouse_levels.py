"""
permouse_levels.py
==================
Do the mice RANK the same way in M1 and in the networks?

Every analysis so far asked whether reaches covary within a mouse. This asks the
weaker, different question: take one number per mouse per system -- that mouse's
typical level of the metric -- and see whether an animal that is low in M1 is
also low in the models. Two mice sitting low in both is evidence of a kind, even
without a strong correlation.

Levels come from the per-reach values in reach_all_metrics.json, summarised as
the MEDIAN over that mouse's reaches. That keeps M1 and every model on exactly
the same reach set, which the report's per-mouse jPCA values do not (analyse_data
picks nj = 2 or 4 depending on how many reaches a mouse has, so its per-mouse
numbers are not comparable across animals -- that is why chunks3 exists).

Reported per metric x architecture:
    rho      Spearman across mice, M1 level vs model level
    p_exact  exact permutation p over all orderings of the mice (8! = 40320),
             which is the honest test at this n -- the asymptotic p is not
    tau      Kendall tau, less sensitive to a single mouse than Spearman
    concord  how many mice fall on the same side of the median in both systems

Read the caveats:
  - tangling levels are not scale invariant, and track reach duration, so a
    per-mouse tangling ranking partly ranks how long that mouse's reaches are
  - with the quality screen M159 keeps 3 reaches and M164 keeps 7, so their M1
    levels are estimated from very little; --variant all uses every reach

Outputs:
    permouse_levels[_allreaches].json
    figures_mouse_ephys/permouse_levels[_allreaches].png    slope + rank panels

Run:  cd scripts/mouse_data && conda run -n myosuite python permouse_levels.py [--variant all]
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
from scipy.stats import spearmanr, kendalltau, rankdata

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import ARCHS, METRICS                  # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL                # noqa: E402

MAX_EXACT = 9        # 9! = 362880 orderings; above this, sample instead
N_SAMPLE = 200000


def exact_perm_p(x, y, rho_obs):
    """Permutation p over orderings of the mice. Exact when n is small."""
    n = len(x)
    rx = rankdata(x)
    ry = rankdata(y)
    obs = abs(rho_obs)
    if n <= MAX_EXACT:
        cnt = tot = 0
        for p in permutations(range(n)):
            r = spearmanr(rx, ry[list(p)]).correlation
            tot += 1
            if np.isfinite(r) and abs(r) >= obs - 1e-12:
                cnt += 1
        return cnt / tot, tot, True
    rng = np.random.default_rng(0)
    cnt = 0
    for _ in range(N_SAMPLE):
        r = spearmanr(rx, rng.permutation(ry)).correlation
        if np.isfinite(r) and abs(r) >= obs - 1e-12:
            cnt += 1
    return cnt / N_SAMPLE, N_SAMPLE, False


def levels(points, mice):
    """{system: {metric: array over mice}} -- median of the per-reach values."""
    out = {}
    for s in ["m1"] + [t for t, _ in ARCHS]:
        out[s] = {}
        for mk, _ in METRICS:
            out[s][mk] = np.array([np.nanmedian(points[m][s][mk]) for m in mice])
    return out


def figure(lv, mice, stats, suffix):
    fig, axes = plt.subplots(2, len(METRICS),
                             figsize=(3.5 * len(METRICS), 7.6))
    for i, (mk, mlab) in enumerate(METRICS):
        m1 = lv["m1"][mk]
        order = np.argsort(m1)                 # mice sorted low -> high in M1

        # top: levels, each system z-scored ACROSS MICE so they share an axis
        ax = axes[0, i]
        zm1 = (m1 - m1.mean()) / (m1.std() + 1e-12)
        ax.plot(range(len(mice)), zm1[order], "-o", color="#222222", lw=2.2, ms=7,
                zorder=5, label="M1")
        for tag, alab in ARCHS:
            v = lv[tag][mk]
            z = (v - v.mean()) / (v.std() + 1e-12)
            ax.plot(range(len(mice)), z[order], "-o", lw=1.2, ms=4.5, alpha=.85,
                    zorder=3, label=alab)
        ax.set_xticks(range(len(mice)))
        ax.set_xticklabels([f"M{mice[j]}" for j in order], fontsize=7, rotation=45)
        ax.set_ylabel("level (z across mice)", fontsize=8)
        ax.set_title(f"{mlab}\nmice ordered by M1 level", fontsize=9.5)
        ax.axhline(0, color="#bbbbbb", lw=.7, zorder=1)
        if i == 0:
            ax.legend(fontsize=6.5, frameon=False, ncol=2)

        # bottom: M1 rank vs model rank
        ax = axes[1, i]
        for j, (tag, alab) in enumerate(ARCHS):
            st = stats[(mk, tag)]
            rx, ry = rankdata(m1), rankdata(lv[tag][mk])
            ax.scatter(rx + (j - 1.5) * .06, ry, s=30, alpha=.85, lw=0, zorder=3,
                       label=f"{alab}  rho={st['rho']:+.2f}, p={st['p_exact']:.3f}")
        ax.plot([1, len(mice)], [1, len(mice)], color="#999999", lw=.9, ls=":", zorder=1)
        ax.set_xlabel("M1 rank (1 = lowest)", fontsize=8)
        if i == 0:
            ax.set_ylabel("model rank", fontsize=8)
        ax.legend(fontsize=6, frameon=False, loc="upper left")
        ax.set_title("rank agreement across mice", fontsize=9)
    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--")
    fig.suptitle(f"Per-mouse LEVELS — does a low-M1 mouse sit low in the networks?  "
                 f"n={len(mice)} mice\n"
                 "levels are medians of the per-reach values on matched reaches · "
                 "p is an exact permutation test over mouse orderings", fontsize=12)
    plt.tight_layout()
    stem = f"permouse_levels{suffix}"
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def main():
    variant = "all" if "--variant" in sys.argv and "all" in sys.argv else "keep"
    suffix = "_allreaches" if variant == "all" else ""
    src = HERE / f"reach_all_metrics{suffix}.json"
    d = json.load(open(src))
    points = d["points"]
    mice = sorted(points, key=int)
    print(f"{src.name}: {len(mice)} mice -> " +
          ", ".join(f"M{m}({len(points[m]['m1']['circ'])})" for m in mice))

    lv = levels(points, mice)
    stats = {}
    print(f"\n{'metric':13s}{'arch':9s}{'rho':>7}{'p_exact':>10}{'tau':>7}"
          f"{'concord':>9}   mice low in BOTH")
    for mk, mlab in METRICS:
        m1 = lv["m1"][mk]
        lo_m1 = m1 < np.median(m1)
        for tag, alab in ARCHS:
            v = lv[tag][mk]
            rho = float(spearmanr(m1, v).correlation)
            tau = float(kendalltau(m1, v).correlation)
            p, ntot, exact = exact_perm_p(m1, v, rho)
            lo_v = v < np.median(v)
            both_lo = [mice[j] for j in range(len(mice)) if lo_m1[j] and lo_v[j]]
            concord = int(np.sum(lo_m1 == lo_v))
            stats[(mk, tag)] = dict(rho=rho, tau=tau, p_exact=float(p),
                                    exact=exact, n_perm=int(ntot),
                                    concord=concord, n_mice=len(mice),
                                    both_low=both_lo,
                                    both_high=[mice[j] for j in range(len(mice))
                                               if (not lo_m1[j]) and (not lo_v[j])])
            print(f"{mlab:13s}{alab:9s}{rho:+7.2f}{p:10.3f}{tau:+7.2f}"
                  f"{concord:>6}/{len(mice)}   " +
                  " ".join(f"M{x}" for x in both_lo))

    figure(lv, mice, stats, suffix)
    json.dump({"variant": variant, "mice": mice,
               "levels": {s: {mk: list(map(float, v)) for mk, v in d2.items()}
                          for s, d2 in lv.items()},
               "stats": [dict(metric=k[0], arch=k[1], **v) for k, v in stats.items()]},
              (HERE / f"permouse_levels{suffix}.json").open("w"), indent=1)
    print(f"\nwrote permouse_levels{suffix}.json")


if __name__ == "__main__":
    main()
