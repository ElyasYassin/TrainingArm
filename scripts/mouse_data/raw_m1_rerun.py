"""
raw_m1_rerun.py
===============
Every M1-vs-network test, re-run with RAW M1: spike counts in 10 ms bins over
reach onset .. onset + 1/3 s. No smoothing, no resampling, no z-scoring, no
normalisation; units that never fire in a mouse are dropped (they carry no
data). To keep the comparison symmetric nothing else is normalised either:
network hidden states and kinematics enter raw, resampled onto M1's native
10 ms bins (M1 is never resampled).

Tests (same definitions as the smoothed versions):
  1 level        metrics on reach-averaged trajectories (Russo tangling;
                 turns; reach_metrics R2_skew, Complex-eig, Antisymmetry,
                 Circulation with NORMALIZE off); fold-distance to each mouse's
                 M1; trained vs untrained "closer to M1" (Wilcoxon paired by
                 seed, Holm); conditions compared (recurrent archs pooled)
  2 across mice  per seed Pearson r over 6 mice (tangling in log), trained vs
                 untrained                            (candidate_mouse_corr.py)
  3 per reach    per-reach tangling, within-mouse Spearman, Stouffer Z
                                                      (reach_tangling_corr.py)
  4 extremes     top/bottom 20% most tangled reaches shared, permutation p
                                                      (tangling_extremes.py)
  5 RSA / CCA    reach RDMs (+ partial for kinematics), cross-validated CCA on
                 full and residual trajectories, reach-shuffle null
                                                      (m1_rsa_cca.py)
M1 reliability (unit split-half) for per-reach tangling and RSA.

Output: raw_m1_rerun.json
Run:    cd scripts/mouse_data && conda run -n myosuite python raw_m1_rerun.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr, wilcoxon, mannwhitneyu, ttest_1samp

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import reach_all_metrics as RAM                                        # noqa: E402
from reach_all_metrics import reach_metrics                            # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from tangling_compare import CLS, CONDS, CLAB, inputs_for              # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from metrics_vs_untrained import holm, ALAB, UNTR                      # noqa: E402
from m1_rsa_cca import rdm, residual, partial_spearman, cv_cca, mean_fisher  # noqa: E402

RAM.NORMALIZE = False
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
METRICS = ["tangling", "turns", "r2_skew", "eigscore", "antisym", "circ"]
MLAB = {"tangling": "Tangling", "turns": "Net turns", "r2_skew": "R2_skew", "eigscore": "Complex-eig",
        "antisym": "Antisymmetry", "circ": "Circulation"}
N_PERM, N_SPLIT = 500, 20
OUT = HERE / "raw_m1_rerun.json"
rng = np.random.default_rng(111)
T = lambda A: tangling(A, 6, 0.1, "median")                             # noqa: E731


def turns_raw(A):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    ang = np.unwrap(np.arctan2(P[:, 1], P[:, 0]))
    return abs(float((ang[-1] - ang[0]) / (2 * np.pi)))


def metrics_raw(A):
    d = reach_metrics(np.asarray(A, float))
    out = {k: float(d[k]) for k in ("r2_skew", "eigscore", "antisym", "circ")}
    out["tangling"] = T(A)
    out["turns"] = turns_raw(A)
    return out


def stouffer(x_by, y_by):
    zs = []
    for m in x_by:
        x, y = np.asarray(x_by[m]), np.asarray(y_by[m])
        if len(x) < 4:
            continue
        rho = spearmanr(x, y).correlation
        if np.isfinite(rho):
            zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(len(x) - 3))
    return float(np.sum(zs) / np.sqrt(len(zs)))


def extremes(m1, net, mice):
    """shared reaches among top-20% and bottom-20%, summed over mice, + perm p."""
    def sc(a_by, b_by):
        s = 0
        for m in mice:
            a, b = a_by[m], b_by[m]
            k = max(1, int(round(.2 * len(a))))
            oa, ob = np.argsort(a), np.argsort(b)
            s += len(set(oa[-k:]) & set(ob[-k:])) + len(set(oa[:k]) & set(ob[:k]))
        return s
    obs = sc(m1, net)
    null = [sc(m1, {m: rng.permutation(net[m]) for m in mice}) for _ in range(N_PERM)]
    return obs, float((1 + sum(x >= obs for x in null)) / (1 + N_PERM))


def main():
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

    # ---------------- raw M1
    M1 = {}
    for m in mice:
        C = np.stack([c.astype(float) for c in m1_counts(m, gids[m])])     # reaches x bins x units
        M1[m] = C[..., C.sum((0, 1)) > 0]
    NB = M1[mice[0]].shape[1]
    print(f"raw M1: {NB} bins of 10 ms; units per mouse "
          + " ".join(f"M{m} {M1[m].shape[2]}" for m in mice)
          + f"; mean spikes per unit per reach {np.mean([M1[m].sum(1).mean() for m in mice]):.2f}", flush=True)
    KIN = {m: np.stack([fast_resample(bm[m][g][2], NB) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm

    m1_lvl = {m: metrics_raw(M1[m].mean(0)) for m in mice}
    kin_lvl = {m: metrics_raw(KIN[m].mean(0)) for m in mice}
    m1_reachT = {m: np.array([T(r) for r in M1[m]]) for m in mice}
    rdm_m1 = {m: rdm(residual(M1[m])) for m in mice}
    rdm_kin = {m: rdm(residual(KIN[m])) for m in mice}
    perms = {m: rng.permutation(len(gids[m])) for m in mice}

    # reliability
    relT, relR = [], []
    for _ in range(N_SPLIT):
        A, B, rs = {}, {}, []
        for m in mice:
            p = rng.permutation(M1[m].shape[2])
            h1, h2 = p[: len(p) // 2], p[len(p) // 2:]
            A[m] = [T(r[:, h1]) for r in M1[m]]
            B[m] = [T(r[:, h2]) for r in M1[m]]
            rs.append(spearmanr(rdm(residual(M1[m][..., h1])), rdm(residual(M1[m][..., h2]))).correlation)
        relT.append(stouffer(A, B))
        relR.append(mean_fisher(rs))
    res = {"mice": mice, "n_bins": NB, "n_reaches": {m: len(gids[m]) for m in mice},
           "M1_level": {k: float(np.median([m1_lvl[m][k] for m in mice])) for k in METRICS},
           "kin_level": {k: float(np.median([kin_lvl[m][k] for m in mice])) for k in METRICS},
           "reliability": dict(per_reach_tangling_Z=float(np.median(relT)), rsa_rho=float(np.median(relR))),
           "kin_vs_m1": dict(reach_Z=stouffer(m1_reachT, {m: [T(r) for r in KIN[m]] for m in mice}),
                             rsa=mean_fisher([spearmanr(rdm_m1[m], rdm_kin[m]).correlation for m in mice]),
                             cca_full=float(np.mean([cv_cca(M1[m], KIN[m]) for m in mice])),
                             cca_full_shuf=float(np.mean([cv_cca(M1[m], KIN[m], perms[m]) for m in mice])),
                             cca_resid=float(np.mean([cv_cca(residual(M1[m]), residual(KIN[m])) for m in mice])),
                             cca_resid_shuf=float(np.mean([cv_cca(residual(M1[m]), residual(KIN[m]), perms[m])
                                                           for m in mice]))),
           "nets": {}}
    print("M1 level: " + "  ".join(f"{MLAB[k]} {v:.3g}" for k, v in res["M1_level"].items()))
    print("kinematics level: " + "  ".join(f"{MLAB[k]} {v:.3g}" for k, v in res["kin_level"].items()))
    print(f"reliability: per-reach tangling split-half Z {res['reliability']['per_reach_tangling_Z']:+.2f}, "
          f"RSA split-half rho {res['reliability']['rsa_rho']:+.3f}", flush=True)

    # ---------------- networks
    for cond, prefix, archs in CONDS:
        for trained in (True, False):
            for tag in archs:
                if not trained and tag == "gru_linear":
                    continue
                rows = []
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                    n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    H = {}
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            h = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        h = np.stack([fast_resample(x, NB) for x in h[:, off:]])
                        H[m] = h[..., np.ptp(h, axis=(0, 1)) > 1e-9]
                    lvl = {m: metrics_raw(H[m].mean(0)) for m in mice}
                    reachT = {m: np.array([T(r) for r in H[m]]) for m in mice}
                    ext, ext_p = extremes(m1_reachT, reachT, mice)
                    rsa, prsa, cf, cfs, cr, crs = [], [], [], [], [], []
                    for m in mice:
                        rn = rdm(residual(H[m]))
                        rsa.append(spearmanr(rdm_m1[m], rn).correlation)
                        prsa.append(partial_spearman(rdm_m1[m], rn, rdm_kin[m]))
                        cf.append(cv_cca(M1[m], H[m]))
                        cfs.append(cv_cca(M1[m], H[m], perms[m]))
                        cr.append(cv_cca(residual(M1[m]), residual(H[m])))
                        crs.append(cv_cca(residual(M1[m]), residual(H[m]), perms[m]))
                    row = {"level": {k: [lvl[m][k] for m in mice] for k in METRICS},
                           "reach_Z": stouffer(m1_reachT, reachT), "extremes": ext, "extremes_p": ext_p,
                           "rsa": mean_fisher(rsa), "rsa_partial": mean_fisher(prsa),
                           "cca_full": float(np.mean(cf)) - float(np.mean(cfs)),
                           "cca_resid": float(np.mean(cr)) - float(np.mean(crs)),
                           "cca_full_raw": float(np.mean(cf))}
                    for k in ("tangling", "r2_skew", "antisym"):
                        f = np.log if k == "tangling" else (lambda x: x)
                        row[f"mouse_r_{k}"] = float(pearsonr(f(np.array(row["level"][k])),
                                                             f(np.array([m1_lvl[m][k] for m in mice])))[0])
                    rows.append(row)
                res["nets"][f"{cond}|{'trained' if trained else 'untrained'}|{tag}"] = rows
            print(f"   {cond} done", flush=True)

    summarise(res, mice, m1_lvl)
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


def fold(rows, k, m1v):
    """per network: median over mice of |log net - log M1| (seeds,)"""
    return np.array([np.median(np.abs(np.log(np.abs(r["level"][k]) + 1e-12) - np.log(np.abs(m1v) + 1e-12)))
                     for r in rows])


def summarise(res, mice, m1_lvl):
    N = res["nets"]
    tr_keys = [k for k in N if "|trained|" in k]
    unt = lambda k: f"{k.split('|')[0]}|untrained|{UNTR.get(k.split('|')[2], k.split('|')[2])}"  # noqa: E731
    m1v = {k: np.array([m1_lvl[m][k] for m in mice]) for k in METRICS}

    # 1 level: trained vs untrained, values + closer to M1
    print(f"\n{'=' * 100}\n1  LEVEL (reach-averaged). M1 median: "
          + "  ".join(f"{MLAB[k]} {res['M1_level'][k]:.3g}" for k in METRICS)
          + "\n   kinematics: " + "  ".join(f"{MLAB[k]} {res['kin_level'][k]:.3g}" for k in METRICS)
          + f"\n{'=' * 100}")
    tests = []
    for k in tr_keys:
        for mk in METRICS:
            a, b = fold(N[k], mk, m1v[mk]), fold(N[unt(k)], mk, m1v[mk])
            va = np.median([np.median(r["level"][mk]) for r in N[k]])
            vb = np.median([np.median(r["level"][mk]) for r in N[unt(k)]])
            tests.append(dict(net=k, metric=mk, val_tr=float(va), val_un=float(vb),
                              fold_tr=float(np.exp(np.median(a))), fold_un=float(np.exp(np.median(b))),
                              p=float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0))
    for t, pa in zip(tests, holm(np.array([t["p"] for t in tests]))):
        t["p_holm"] = float(pa)
        t["verdict"] = ("closer" if t["fold_tr"] < t["fold_un"] else "further") if pa < .05 else "n.s."
    res["level_tests"] = tests
    for mk in METRICS:
        print(f"\n  {MLAB[mk]}  (value untrained -> trained; fold from M1 untrained -> trained)")
        for t in [x for x in tests if x["metric"] == mk]:
            print(f"    {t['net']:28s}{t['val_un']:9.3g} -> {t['val_tr']:9.3g}    x{t['fold_un']:6.2f} -> x{t['fold_tr']:6.2f}"
                  f"   p_holm {t['p_holm']:.1e}  {t['verdict']}")
    print("\n  closer/further to M1 with training, per condition (significant, Holm):")
    for cond, _, _ in CONDS:
        T_ = [t for t in tests if t["net"].startswith(cond + "|")]
        print(f"    {CLAB[cond]:18s} closer {sum(t['verdict'] == 'closer' for t in T_):2d}  "
              f"further {sum(t['verdict'] == 'further' for t in T_):2d}  of {len(T_)}")

    # condition ranking (recurrent pooled), overall + tangling
    print("\n  conditions, trained recurrent archs pooled (60 nets): median fold from M1")
    rec = ["rnn", "gru_linear", "pure_rnn"]
    per = {}
    for cond, _, _ in CONDS:
        rows = [r for t in rec for r in N[f"{cond}|trained|{t}"]]
        per[cond] = {mk: fold(rows, mk, m1v[mk]) for mk in METRICS}
        per[cond]["overall"] = np.mean([per[cond][mk] for mk in METRICS], 0)
    for mk in METRICS + ["overall"]:
        order = sorted(per, key=lambda c: np.median(per[c][mk]))
        print(f"    {MLAB.get(mk, 'Overall'):13s} " + "  <  ".join(
            f"{CLAB[c]} x{np.exp(np.median(per[c][mk])):.2f}" for c in order)
            + f"   (best vs 2nd p {mannwhitneyu(per[order[0]][mk], per[order[1]][mk]).pvalue:.1e},"
              f" best vs worst p {mannwhitneyu(per[order[0]][mk], per[order[-1]][mk]).pvalue:.1e})")

    # 2-5 correlation tests
    print(f"\n{'=' * 100}\n2-5  CORRELATION TESTS, mean over 20 seeds: trained (untrained)   "
          f"[* trained > untrained, Wilcoxon p < .05]\n"
          f"   M1 reliability: per-reach tangling split-half Z {res['reliability']['per_reach_tangling_Z']:+.2f}; "
          f"RSA split-half rho {res['reliability']['rsa_rho']:+.3f}\n"
          f"   kinematics vs M1: per-reach Z {res['kin_vs_m1']['reach_Z']:+.2f}, RSA {res['kin_vs_m1']['rsa']:+.3f}, "
          f"CCA full-shuf {res['kin_vs_m1']['cca_full'] - res['kin_vs_m1']['cca_full_shuf']:+.3f}, "
          f"CCA resid-shuf {res['kin_vs_m1']['cca_resid'] - res['kin_vs_m1']['cca_resid_shuf']:+.3f}\n{'=' * 100}")
    cols = ["mouse_r_tangling", "mouse_r_r2_skew", "mouse_r_antisym", "reach_Z", "extremes",
            "rsa", "rsa_partial", "cca_full", "cca_resid"]
    print(f"{'network':28s}" + "".join(f"{c.replace('mouse_r_', 'r_'):>17s}" for c in cols))
    corr = {}
    for k in tr_keys:
        cells = []
        corr[k] = {}
        for c in cols:
            a = np.array([r[c] for r in N[k]], float)
            b = np.array([r[c] for r in N[unt(k)]], float)
            p = float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0
            corr[k][c] = dict(trained=float(a.mean()), untrained=float(b.mean()), p=p,
                              p_zero=float(ttest_1samp(a, 0).pvalue) if c != "extremes" else None)
            cells.append(f"{a.mean():+7.3f}({b.mean():+6.2f}){'*' if p < .05 and a.mean() > b.mean() else ' '}")
        print(f"{k:28s}" + "".join(f"{c:>17s}" for c in cells))
    ex_ch = sum(2 * max(1, int(round(.2 * n))) ** 2 / n for n in res["n_reaches"].values())
    print(f"  (extremes = shared top/bottom-20% reaches summed over mice; chance {ex_ch:.2f})")
    for k in tr_keys:
        print(f"    {k:28s} extremes significant (perm p < .05) in "
              f"{sum(r['extremes_p'] < .05 for r in N[k])}/20 seeds; untrained "
              f"{sum(r['extremes_p'] < .05 for r in N[unt(k)])}/20")
    res["corr_tests"] = corr


if __name__ == "__main__":
    main()
