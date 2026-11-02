"""
tangling_robust.py
==================
Robustness of the tangling result to its analysis choices, in-sample and on
out-of-fold networks.

The result being checked (tangling_compare.py, tangling_corr.py):
    (1) reach-averaged M1 is less tangled than its spike shuffle (6/6 mice)
    (2) M1 is far less tangled than muscles and kinematics (6/6)
    (3) every network is more tangled than M1 except cue-only GRUs, which match it
    (4) across mice, delay-driven networks reproduce M1's ordering; cue-only do not
Choices varied: K (top PCs) in {3, 6, 10}; ALPHA (eps = ALPHA x variance) in
{0.05, 0.1, 0.2}; summary of Q(t) in {median, 90th percentile} -> 18 variants.

Averaged trajectories are built once and cached (tangling_robust_cache.pkl):
M1 raw smoothed (units >= 1 spike/reach) + N_SHUF spike shuffles per mouse,
muscles, kinematics, and trained networks (kin, fb25only, fb50only, cue;
N_SEEDS seeds, in-sample checkpoints). --oof swaps the networks for the
out-of-fold averages in cv_tangling_avgs.pkl (cv_tangling.py).

Output: tangling_robust{,_oof}.json
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_robust.py [--oof]
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, shuffle_counts, fast_resample  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, CONDS, rangenorm, inputs_for         # noqa: E402

KS, ALPHAS, SUMS = (3, 6, 10), (0.05, 0.1, 0.2), ("median", "p90")
N_SHUF, N_SEEDS = 100, 10
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"][:N_SEEDS]
CACHE = HERE / "tangling_robust_cache.pkl"
rng = np.random.default_rng(51)


def tangling(A, k, alpha, summ):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    X = X @ Vt[:k].T
    dX = np.gradient(X, axis=0)
    eps = alpha * float(np.sum(X.var(0)))
    q = (np.sum((dX[:, None] - dX[None]) ** 2, -1) /
         (np.sum((X[:, None] - X[None]) ** 2, -1) + eps))
    np.fill_diagonal(q, 0.0)
    Q = q.max(1)
    return float(np.median(Q) if summ == "median" else np.percentile(Q, 90))


def build_cache():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    del al, wk
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]])
          for m in mice}
    c = {"mice": mice, "sys": {}, "m1_shuf": {}}
    c["sys"]["muscles"] = {m: rangenorm(np.mean([resample(bm[m][g][1]) for g in gids[m]], 0))
                           for m in mice}
    c["sys"]["kinematics"] = {m: rangenorm(np.mean([resample(bm[m][g][2]) for g in gids[m]], 0))
                              for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm

    def m1avg(Cs, ku):
        return np.mean([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))
                        for C in Cs], 0)[:, ku]
    c["sys"]["M1"] = {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        c["sys"]["M1"][m] = m1avg(Cs, ku)
        c["m1_shuf"][m] = [m1avg([shuffle_counts(C) for C in Cs], ku) for _ in range(N_SHUF)]
        print(f"   M1 M{m} done", flush=True)
    for cond, prefix, archs in CONDS:
        for tag in archs:
            for s in SEEDS:
                torch.manual_seed(s)
                U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                             map_location=DEVICE, weights_only=True))
                n.eval()
                for m in mice:
                    U, off = inputs_for(cond, Xm[m])
                    with torch.no_grad():
                        Ut = torch.from_numpy(U).to(DEVICE)
                        H = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                    c["sys"].setdefault(f"{cond}|{tag}|{s}", {})[m] = rangenorm(
                        np.mean([resample(h) for h in H[:, off:]], 0))
        print(f"   {cond} cached", flush=True)
    pickle.dump(c, open(CACHE, "wb"))
    return c


def oof_systems(mice):
    avgs = pickle.load(open(HERE / "cv_tangling_avgs.pkl", "rb"))
    out = {}
    for (cond, tag, s, m), a in avgs.items():
        out.setdefault(f"{cond}|{tag}|{s}", {})[m] = rangenorm(a)
    return out


def evaluate(c, nets, k, alpha, summ):
    mice = c["mice"]
    T = lambda A: tangling(A, k, alpha, summ)                       # noqa: E731
    m1 = {m: T(c["sys"]["M1"][m]) for m in mice}
    shuf_beats = sum((1 + sum(T(S) <= m1[m] for S in c["m1_shuf"][m])) / (1 + N_SHUF) < .05
                     for m in mice)
    out = {"M1": float(np.median(list(m1.values()))), "M1_beats_shuffle": int(shuf_beats)}
    for ref in ("muscles", "kinematics"):
        v = {m: T(c["sys"][ref][m]) for m in mice}
        out[ref] = dict(level=float(np.median(list(v.values()))),
                        n_above_m1=int(sum(v[m] > m1[m] for m in mice)))
    groups = {}
    for key, per in nets.items():
        cond, tag, _ = key.split("|")
        groups.setdefault(f"{cond}|{tag}", []).append({m: T(per[m]) for m in mice})
    for g, seeds in groups.items():
        v = {m: float(np.median([sd[m] for sd in seeds])) for m in mice}
        rho = spearmanr([m1[m] for m in mice], [v[m] for m in mice]).correlation
        out[g] = dict(level=float(np.median(list(v.values()))),
                      n_above_m1=int(sum(v[m] > m1[m] for m in mice)), rho=float(rho))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", action="store_true")
    oof = ap.parse_args().oof
    c = build_cache()
    nets = oof_systems(c["mice"]) if oof else {k: v for k, v in c["sys"].items() if "|" in k}
    res = {}
    for k, a, s in itertools.product(KS, ALPHAS, SUMS):
        res[f"K{k}|a{a}|{s}"] = evaluate(c, nets, k, a, s)
        print(f"   K={k} alpha={a} {s} done", flush=True)
    out = HERE / f"tangling_robust{'_oof' if oof else ''}.json"
    json.dump(res, out.open("w"), indent=1)
    report(res)
    print(f"wrote {out.name}")


def report(res):
    groups = sorted({g for r in res.values() for g in r if "|" in g},
                    key=lambda g: ([c for c, _, _ in CONDS].index(g.split("|")[0]), g))
    nv = len(res)
    print(f"\n{'=' * 100}\nACROSS {nv} VARIANTS (K x alpha x summary)\n{'=' * 100}")
    print(f"  M1 beats its shuffle: in 6/6 mice for "
          f"{sum(r['M1_beats_shuffle'] == 6 for r in res.values())}/{nv} variants; "
          f">= 5/6 for {sum(r['M1_beats_shuffle'] >= 5 for r in res.values())}/{nv}")
    for ref in ("muscles", "kinematics"):
        print(f"  {ref:10s} more tangled than M1 in 6/6 mice: "
              f"{sum(r[ref]['n_above_m1'] == 6 for r in res.values())}/{nv} variants; "
              f"ratio to M1 {min(r[ref]['level'] / r['M1'] for r in res.values()):.1f}-"
              f"{max(r[ref]['level'] / r['M1'] for r in res.values()):.1f}x")
    print(f"\n  {'network':22s}{'ratio to M1 (range)':>22}{'above M1 in 6/6':>17}"
          f"{'rho w/ M1 (range)':>22}{'rho>=0.8':>10}")
    for g in groups:
        ratios = [r[g]["level"] / r["M1"] for r in res.values()]
        rhos = [r[g]["rho"] for r in res.values()]
        print(f"  {g:22s}{min(ratios):>11.2f}-{max(ratios):<9.2f}"
              f"{sum(r[g]['n_above_m1'] == 6 for r in res.values()):>10}/{nv}"
              f"{min(rhos):>+14.2f}..{max(rhos):+.2f}{sum(x >= .8 for x in rhos):>7}/{nv}")


if __name__ == "__main__":
    main()
