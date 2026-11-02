"""
m1_permouse_grain.py
====================
Model vs M1, WITHIN each mouse, one correlation per mouse x metric x architecture.

The standard pipeline reduces each mouse to one number and correlates 8 mice.
This asks the question one level down: inside a single animal, do the units of
analysis on which the model looks more rotational also look more rotational in
that animal's M1? Mouse identity cannot contribute, because nothing is ever
compared across animals.

Two grains, run side by side:

  reaches   one point per reach. Only circulation and tangling are defined on a
            single trajectory -- the jPCA metrics need >= 3 conditions and do
            not exist at this grain.

  chunks3   one point per block of 3 reaches, the same K=3 convention as
            chunks3_points.py. analyse_data gives nj=2 for every 3-reach block,
            so all blocks are measured identically, and _select_best returns all
            3 keys, so the per-system selection bias that sinks best-8 cannot
            act here. All five metrics, plus r2_full carried for fit quality.

Power warning, and it is the whole story at chunk grain. Per-mouse n is the
number of blocks: M271 ~30, the next four mice 7-9, M49 ~4, and M159/M164 fall
out below MIN_POINTS. Only M271 is powered on its own. Read the table as a
pattern of signs across mice, not as seven independent tests.

Both Pearson and Spearman are reported: Pearson to match chunks3_analysis.py,
Spearman because n is small and single blocks can be outliers.

Outputs:
    m1_permouse_grain.json

Run:  cd scripts/mouse_data && conda run -n myosuite python m1_permouse_grain.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES                       # noqa: E402
from rotation_metrics import analyse_data                  # noqa: E402
from reach_quality import keep_gids                        # noqa: E402
from arch_link_reach_corr import reach_metrics             # noqa: E402

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
CHUNK_METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
                 ("antisym", "Antisymmetry"), ("circ", "Circulation"),
                 ("tangling", "Tangling")]
REACH_METRICS = [("circ", "Circulation"), ("tangling", "Tangling")]
CARRY = ("r2_skew", "eigscore", "antisym", "circ", "tangling", "r2_full")
K = 3
MIN_POINTS = 4          # an r on 3 points is not a measurement
OUT = HERE / "m1_permouse_grain.json"


def pool_reaches():
    """{mouse: [gids]} on the v2 filter, present in both caches."""
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    keep = keep_gids("v2")
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in v2.get(m, {})]
            for m in al}
    return al, v2, {m: g for m, g in pool.items() if len(g) >= K * MIN_POINTS}


def src_for(sysk, al, v2, m):
    """Which cache holds this system, and under which key."""
    if sysk == "m1":
        return al[m], "m1_new"
    return v2[m], sysk


def build_reach_points(al, v2, pool):
    """{mouse: {system: {metric: [per-reach values]}}}"""
    out = {}
    for m in sorted(pool, key=int):
        rec = {}
        for sysk in ["m1"] + [t for t, _ in ARCHS]:
            src, key = src_for(sysk, al, v2, m)
            vals = [reach_metrics(np.asarray(src[g][key], float)) for g in pool[m]]
            rec[sysk] = {mk: [v[mk] for v in vals] for mk, _ in REACH_METRICS}
        out[m] = rec
        print(f"   M{m:<4} {len(pool[m]):>3} reaches")
    return out


def build_chunk_points(al, v2, pool):
    """{mouse: {system: {metric: [per-block values]}}}, blocks of K reaches."""
    out = {}
    for m in sorted(pool, key=int):
        g = pool[m]
        rec = {s: {k: [] for k in CARRY} for s in ["m1"] + [t for t, _ in ARCHS]}
        nb = 0
        for i in range(len(g) // K):
            grp = g[i * K:(i + 1) * K]
            got = {}
            for sysk in rec:
                src, key = src_for(sysk, al, v2, m)
                r = analyse_data({j: src[x][key] for j, x in enumerate(grp)}, TIMES)
                if r is None:
                    got = None
                    break
                got[sysk] = {k: float(r[k]) for k in CARRY}
            if got is None:
                continue                      # drop the block for EVERY system
            for sysk, v in got.items():
                for k in CARRY:
                    rec[sysk][k].append(v[k])
            nb += 1
        out[m] = rec
        print(f"   M{m:<4} {len(g):>3} reaches -> {nb:>2} blocks")
    return out


def corr_table(points, metrics, mice, grain):
    """One row per mouse x metric x architecture."""
    rows = []
    for m in mice:
        for mk, mlab in metrics:
            x = np.asarray(points[m]["m1"][mk], float)
            for tag, alab in ARCHS:
                y = np.asarray(points[m][tag][mk], float)
                ok = np.isfinite(x) & np.isfinite(y)
                n = int(ok.sum())
                if n < MIN_POINTS:
                    continue
                r, pr = pearsonr(x[ok], y[ok])
                rho, ps = spearmanr(x[ok], y[ok])
                rows.append(dict(grain=grain, mouse=m, metric=mk, metric_label=mlab,
                                 arch=tag, arch_label=alab, n=n,
                                 r=float(r), p_pearson=float(pr),
                                 rho=float(rho) if np.isfinite(rho) else None,
                                 p_spearman=float(ps) if np.isfinite(ps) else None))
    return rows


def print_grain(rows, metrics, mice, title):
    print(f"\n{'='*80}\n{title}\n{'='*80}")
    by = {(r["mouse"], r["metric"], r["arch"]): r for r in rows}
    for mk, mlab in metrics:
        print(f"\n  {mlab}")
        print(f"    {'mouse':7s}{'n':>4}   " +
              "".join(f"{a:>12s}" for _, a in ARCHS) + "   (Pearson r)")
        for m in mice:
            got = [by.get((m, mk, t)) for t, _ in ARCHS]
            if not any(got):
                continue
            n = next(g["n"] for g in got if g)
            line = f"    M{m:<6}{n:>4}   "
            for g in got:
                if g is None:
                    line += f"{'--':>12s}"
                else:
                    line += f"{g['r']:>+11.2f}" + ("*" if g["p_pearson"] < 0.05 else " ")
            print(line)
        # sign summary across mice, the only thing n=4-9 supports
        for tag, alab in ARCHS:
            vs = [by[(m, mk, tag)]["r"] for m in mice if (m, mk, tag) in by]
            if vs:
                print(f"      {alab:<9s} median r={np.median(vs):+.2f}  "
                      f"{sum(v > 0 for v in vs)}/{len(vs)} mice > 0")


def main():
    al, v2, pool = pool_reaches()
    mice = sorted(pool, key=int)
    print(f"{len(mice)} mice on the v2 filter with >= {K*MIN_POINTS} reaches")

    print("\nbuilding reach-grain points")
    rpts = build_reach_points(al, v2, pool)
    print("\nbuilding chunk-grain points (K=3, jPCA per block)")
    cpts = build_chunk_points(al, v2, pool)

    rrows = corr_table(rpts, REACH_METRICS, mice, "reaches")
    crows = corr_table(cpts, CHUNK_METRICS, mice, "chunks3")

    print_grain(rrows, REACH_METRICS, mice,
                "GRAIN 1 - reaches.  Each point is one reach, model vs that mouse's M1")
    print_grain(crows, CHUNK_METRICS, mice,
                "GRAIN 2 - chunks3.  Each point is a 3-reach block, model vs that mouse's M1")

    json.dump({"min_points": MIN_POINTS, "K": K,
               "n_reaches": {m: len(pool[m]) for m in mice},
               "reaches": rrows, "chunks3": crows,
               "points_chunks3": {m: {s: {k: list(map(float, v)) for k, v in d.items()}
                                      for s, d in cpts[m].items()} for m in mice},
               "points_reaches": {m: {s: {k: list(map(float, v)) for k, v in d.items()}
                                      for s, d in rpts[m].items()} for m in mice}},
              OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
