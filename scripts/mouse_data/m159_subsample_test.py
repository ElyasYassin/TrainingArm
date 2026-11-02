"""
m159_subsample_test.py
======================
Is mouse 159 really different, or is it just measured on 3 reaches?

M159 contributes only 3 v2 reaches, so its per-mouse M1 rotation values come
from a 3-condition jPCA fit (analyse_data drops to 2 jPCs), while mice with
>= 8 reaches are fit on 8 conditions with 4 jPCs. A small, differently-fit
sample can look extreme on its own.

Test (requested 2026-10-06): put every other mouse on the same footing by
drawing 3 random reaches from it, computing the same statistic with the same
estimator, and repeating N times. M159 is compared against that null:

    p = (1 + k) / (1 + N)

k = number of null samples at least as extreme as M159 in the predicted
direction -- tangling >= M159's (more tangling), circulation <= M159's (less
circulation). Two nulls:
    pooled     N_POOLED draws; each picks one other mouse uniformly, then 3 of
               its reaches without replacement
    per mouse  N_PER draws of 3 reaches from each other mouse separately; if
               M159's effect is real it should beat every mouse

Estimators:
    jpca       rotation_metrics.analyse_data on the 3 reaches as conditions
               (the per-mouse estimator granularity_full.py uses)
    per-reach  median over the 3 reaches of reach_all_metrics.reach_metrics
               (single-reach fits; no jPCA across reaches)

Systems: M1 (traj_by_mouse_aligned.pkl "m1_new", the model-window rasters used
throughout) and, as context, the kinematics (traj_with_kin.pkl).

Reach pool: v2-kept reaches present in both pickles; mice with >= 3 reaches.

Outputs:
    m159_subsample_test.json
    figures_mouse_ephys/m159_subsample_test.{png,svg}

Run:  cd scripts/mouse_data && conda run -n myosuite python m159_subsample_test.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES                                   # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from rotation_metrics import analyse_data                              # noqa: E402
from reach_all_metrics import reach_metrics                            # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

TARGET, K = "159", 3
N_WORKERS = 6
N_POOLED, N_PER = 10000, 2000
STATS = [("tangling", "Tangling", "greater"), ("circ", "Circulation", "less")]
SYSTEMS = [("m1", "M1"), ("kin", "kinematics")]
OUT = HERE / "m159_subsample_test.json"
rng = np.random.default_rng(159)


def stat_jpca(trajs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = analyse_data({i: t for i, t in enumerate(trajs)}, TIMES)
    return None if r is None else {k: float(r[k]) for k, _, _ in STATS}


_W = {}


def _init(trajs):
    _W["t"] = trajs


def _work(job):
    m, idx = job
    return stat_jpca([_W["t"][m][i] for i in idx])


def stat_reach(per_reach_vals, idx):
    return {k: float(np.median([per_reach_vals[i][k] for i in idx])) for k, _, _ in STATS}


def p_value(obs, null, direction):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    k = int(np.sum(null >= obs)) if direction == "greater" else int(np.sum(null <= obs))
    return (1 + k) / (1 + null.size), k, int(null.size)


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    pool = {m: sorted(g for g in al[m] if g in keep and g in wk.get(m, {})) for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= K}
    others = sorted((m for m in pool if m != TARGET), key=int)
    print(f"M{TARGET}: {len(pool[TARGET])} reaches; other mice: "
          + ", ".join(f"M{m} ({len(pool[m])})" for m in others))
    assert len(pool[TARGET]) == K, f"M{TARGET} has {len(pool[TARGET])} reaches, expected {K}"

    traj = {s: {m: [np.asarray(al[m][g]["m1_new"] if s == "m1" else wk[m][g]["kin"], float)
                    for g in pool[m]] for m in pool} for s, _ in SYSTEMS}
    del al, wk
    per_reach = {s: {m: [reach_metrics(A) for A in traj[s][m]] for m in pool}
                 for s, _ in SYSTEMS}

    res = {"target": TARGET, "k": K, "n_reaches": {m: len(pool[m]) for m in pool},
           "observed": {}, "pooled": {}, "per_mouse": {}}
    for s, slab in SYSTEMS:
        obs = {"jpca": stat_jpca(traj[s][TARGET]),
               "per_reach": stat_reach(per_reach[s][TARGET], range(K))}
        res["observed"][s] = obs
        t0 = time.time()
        pooled = {"jpca": {k: [] for k, _, _ in STATS}, "per_reach": {k: [] for k, _, _ in STATS}}
        per = {m: {"jpca": {k: [] for k, _, _ in STATS},
                   "per_reach": {k: [] for k, _, _ in STATS}} for m in others}

        # all draws fixed up front from the seeded rng, then jPCA fits in parallel
        jobs = [(others[rng.integers(len(others))],) for _ in range(N_POOLED)]
        jobs = [(m, rng.choice(len(pool[m]), K, replace=False)) for (m,) in jobs]
        owner = ["pooled"] * N_POOLED
        for m in others:
            jobs += [(m, rng.choice(len(pool[m]), K, replace=False)) for _ in range(N_PER)]
            owner += [m] * N_PER
        with mp.Pool(N_WORKERS, initializer=_init, initargs=(traj[s],)) as P:
            fits = P.map(_work, jobs, chunksize=200)
        for (m, idx), j, own in zip(jobs, fits, owner):
            store = pooled if own == "pooled" else per[own]
            r = stat_reach(per_reach[s][m], idx)
            for k_, _, _ in STATS:
                store["jpca"][k_].append(np.nan if j is None else j[k_])
                store["per_reach"][k_].append(r[k_])
        print(f"   {slab}: nulls drawn in {time.time() - t0:.0f}s")

        res["pooled"][s], res["per_mouse"][s] = {}, {}
        for est in ("jpca", "per_reach"):
            for k_, klab, direction in STATS:
                o = obs[est][k_]
                p, k, n = p_value(o, pooled[est][k_], direction)
                nv = np.asarray(pooled[est][k_], float)
                res["pooled"][s][f"{est}|{k_}"] = dict(
                    observed=o, p=p, k=k, N=n, direction=direction,
                    null_median=float(np.nanmedian(nv)),
                    null_lo=float(np.nanpercentile(nv, 2.5)),
                    null_hi=float(np.nanpercentile(nv, 97.5)),
                    percentile=float(np.nanmean(nv < o) * 100), null=nv.tolist())
                res["per_mouse"][s][f"{est}|{k_}"] = {
                    m: dict(zip(("p", "k", "N"), p_value(o, per[m][est][k_], direction)),
                            null_median=float(np.nanmedian(per[m][est][k_])))
                    for m in others}

    json.dump(res, OUT.open("w"), indent=1)
    report(res, others)
    figure(res, others)


def report(res, others):
    for s, slab in SYSTEMS:
        print(f"\n{'=' * 92}\n{slab}: M{TARGET} vs random {K}-reach samples of other mice\n{'=' * 92}")
        for est in ("jpca", "per_reach"):
            for k_, klab, direction in STATS:
                r = res["pooled"][s][f"{est}|{k_}"]
                pm = res["per_mouse"][s][f"{est}|{k_}"]
                beats = sum(v["p"] < .05 for v in pm.values())
                word = "more" if direction == "greater" else "less"
                print(f"  {est:9s} {klab:11s} M{TARGET} {r['observed']:.4g}  null median "
                      f"{r['null_median']:.4g} [95%: {r['null_lo']:.4g}, {r['null_hi']:.4g}]  "
                      f"({r['percentile']:.1f}th pct)   p({word}) = {r['p']:.4f}  "
                      f"[k={r['k']}, N={r['N']}]   beats {beats}/{len(others)} mice at p<.05")
                print("            per mouse p: " + "  ".join(
                    f"M{m} {pm[m]['p']:.3f}" for m in others))


def figure(res, others):
    fig, axes = plt.subplots(len(SYSTEMS), 4, figsize=(18, 4.2 * len(SYSTEMS)))
    for i, (s, slab) in enumerate(SYSTEMS):
        for j, (est, k_, klab, direction) in enumerate(
                [(e, k, kl, d) for e in ("jpca", "per_reach") for k, kl, d in STATS]):
            ax = axes[i, j]
            r = res["pooled"][s][f"{est}|{k_}"]
            nv = np.asarray(r["null"], float)
            nv = nv[np.isfinite(nv)]
            if k_ == "tangling":
                nv = np.log10(nv[nv > 0])
                obs = np.log10(r["observed"])
                ax.set_xlabel(f"log10 {klab}")
            else:
                obs = r["observed"]
                ax.set_xlabel(klab)
            ax.hist(nv, bins=60, color="#cfd5db")
            ax.axvline(obs, color="#b4436c", lw=2.4)
            word = "more" if direction == "greater" else "less"
            ax.set_title(f"{slab} · {est} · {klab}\nM{TARGET} (line) vs {r['N']} random "
                         f"{K}-reach samples · p({word}) = {r['p']:.4f}", fontsize=9.5)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Is M{TARGET} extreme, or just measured on {K} reaches?  "
                 f"Other mice subsampled to {K} reaches, same estimator · "
                 f"p = (1 + k) / (1 + N)", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"m159_subsample_test.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved m159_subsample_test.png/.svg")


if __name__ == "__main__":
    main()
