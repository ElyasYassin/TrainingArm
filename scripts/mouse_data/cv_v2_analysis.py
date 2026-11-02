"""
cv_v2_analysis.py
=================
Every M1 test, re-run on networks trained on v2-kept reaches only
(cv_v2_train.py), using ONLY held-out (out-of-fold) hidden states: each of the
203 analysed reaches is represented by a network that never trained on it.

Untrained controls: the same architectures and seeds, never trained (identical
initial weights to their trained counterpart), fed each reach's input scaled
with that reach's fold scaler.

M1: raw smoothed rates (10 ms bins, 20 ms Gaussian, resampled to 50 points,
units >= 1 spike/reach); 2x smoothing for the per-reach tests where noted.

Tests
  0 task fit      held-out muscle R2 per condition x architecture
  1 level         metrics on reach-averaged trajectories (Russo tangling, turns,
                  R2_skew, Complex-eig, Antisymmetry, Circulation); trained vs
                  untrained (Wilcoxon paired by seed, Holm); verdict vs the
                  kinematics level (beyond / toward input); fold-distance to M1
                  and trained-vs-untrained "closer to M1"; condition ranking
  2 across mice   per seed Pearson r over 6 mice (tangling log, R2_skew, antisym)
  3 per reach     per-reach tangling Stouffer Z vs M1 (default and 2x smooth)
  4 extremes      shared top/bottom-20% tangled reaches (2x smooth), perm p
  5 RSA / CCA     reach RDM (+ partial for kinematics), CV-CCA full / residual
                  minus reach-shuffle

Output: cv_v2_analysis.json
Run:    cd scripts/mouse_data && conda run -n myosuite python cv_v2_analysis.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, pearsonr, wilcoxon, mannwhitneyu
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cv_v2_train import load_v2, inputs, ARCHS, K_FOLD, STATE, HDIR   # noqa: E402
from cv_oof import folds_by_mouse, hidden, CLS                        # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice    # noqa: E402
from arch_rotation_corr import resample                               # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample, all_metrics    # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                         # noqa: E402
from tangling_compare import rangenorm, CLAB                          # noqa: E402
from tangling_robust import tangling                                  # noqa: E402
from metrics_vs_untrained import holm, ALAB, UNTR                     # noqa: E402
from m1_rsa_cca import rdm, residual, partial_spearman, cv_cca, mean_fisher, unitnorm  # noqa: E402

METRICS = ["tangling", "turns", "r2_skew", "eigscore", "antisym", "circ"]
MLAB = {"tangling": "Tangling", "turns": "Net turns", "r2_skew": "R2_skew",
        "eigscore": "Complex-eig", "antisym": "Antisymmetry", "circ": "Circulation"}
CLOSE, N_PERM = 1.25, 500
OUT = HERE / "cv_v2_analysis.json"
rng = np.random.default_rng(121)
T = lambda A: tangling(A, 6, 0.1, "median")                            # noqa: E731


def metrics_of(A):
    d = all_metrics(A)
    d["tangling"] = T(A)
    return {k: float(d[k]) for k in METRICS}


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
    st = pickle.load(open(STATE, "rb"))
    seeds = sorted({k[2] for k in st}, key=lambda s: json.load(open(HERE / "arch_seeds.json"))["seeds"].index(s))
    gids_v2, mouse_of, Xraw, _ = load_v2()
    fold = folds_by_mouse(mouse_of, K_FOLD)

    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in mouse_of and g in al.get(m, {}) and g in wk.get(m, {}))
            for m in mice}
    del al, wk
    KIN = {m: np.stack([resample(bm[m][g][2]) for g in gids[m]]) for m in mice}
    MUS = {m: np.stack([resample(bm[m][g][1]) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    # fold scalers -> each analysed reach's scaled input (for the untrained controls)
    idx = {g: i for i, g in enumerate(gids_v2)}
    fidx = np.array([fold[g] for g in gids_v2])
    scaler = {f: StandardScaler().fit(np.concatenate([Xraw[i] for i in np.where(fidx != f)[0]]))
              for f in range(K_FOLD)}
    Xm = {m: np.stack([scaler[fold[g]].transform(Xraw[idx[g]]).astype(np.float32) for g in gids[m]])
          for m in mice}

    # ---------------- M1
    R1, R2, M1avg = {}, {}, {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        R1[m] = np.stack([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku] for C in Cs])
        R2[m] = np.stack([fast_resample(gaussian_filter1d(C / BIN, 2 * SIG_BINS, axis=0))[:, ku] for C in Cs])
    m1_lvl = {m: metrics_of(R1[m].mean(0)) for m in mice}
    kin_lvl = {m: metrics_of(rangenorm(KIN[m].mean(0))) for m in mice}
    mus_lvl = {m: metrics_of(rangenorm(MUS[m].mean(0))) for m in mice}
    m1T = {m: np.array([T(r) for r in R1[m]]) for m in mice}
    m1T2 = {m: np.array([T(r) for r in R2[m]]) for m in mice}
    sn = {m: R1[m] / (R1[m].reshape(-1, R1[m].shape[-1]).max(0) - R1[m].reshape(-1, R1[m].shape[-1]).min(0) + 5.0)
          for m in mice}
    rdm_m1 = {m: rdm(residual(sn[m])) for m in mice}
    rdm_kin = {m: rdm(residual(unitnorm(KIN[m]))) for m in mice}
    perms = {m: rng.permutation(len(gids[m])) for m in mice}

    # ---------------- networks
    def oof_hidden(cond, tag, s):
        H = {}
        for f in range(K_FOLD):
            z = np.load(HDIR / f"{cond}_{tag}_s{s}_f{f}.npz")
            for g, h in zip(z["gids"], z["H"]):
                H[int(g)] = h.astype(np.float32)
        return {m: np.stack([H[g] for g in gids[m]]) for m in mice}

    def untrained_hidden(cond, tag, s):
        torch.manual_seed(s)
        np.random.seed(s)
        U0, _ = inputs(cond, Xm[mice[0]][:1])
        n = CLS[tag](U0.shape[-1], Mo).to(DEVICE).eval()
        out = {}
        for m in mice:
            U, off = inputs(cond, Xm[m])
            with torch.no_grad():
                h = hidden(n, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
            out[m] = np.stack([resample(x) for x in h])
        return out

    def evaluate(H):
        lvl = {m: metrics_of(rangenorm(H[m].mean(0))) for m in mice}
        rT = {m: np.array([T(rangenorm(h)) for h in H[m]]) for m in mice}
        ex, exp_ = extremes(m1T2, rT, mice)
        rsa, prsa, cf, cr = [], [], [], []
        for m in mice:
            Hn = unitnorm(H[m])
            rn = rdm(residual(Hn))
            rsa.append(spearmanr(rdm_m1[m], rn).correlation)
            prsa.append(partial_spearman(rdm_m1[m], rn, rdm_kin[m]))
            cf.append(cv_cca(sn[m], Hn) - cv_cca(sn[m], Hn, perms[m]))
            cr.append(cv_cca(residual(sn[m]), residual(Hn)) - cv_cca(residual(sn[m]), residual(Hn), perms[m]))
        row = {"level": {k: [lvl[m][k] for m in mice] for k in METRICS},
               "reach_Z": stouffer(m1T, rT), "reach_Z2": stouffer(m1T2, rT),
               "extremes": ex, "extremes_p": exp_, "rsa": mean_fisher(rsa),
               "rsa_partial": mean_fisher(prsa), "cca_full": float(np.mean(cf)), "cca_resid": float(np.mean(cr))}
        for k in ("tangling", "r2_skew", "antisym"):
            f = np.log if k == "tangling" else (lambda x: x)
            row[f"mouse_r_{k}"] = float(pearsonr(f(np.array(row["level"][k])),
                                                 f(np.array([m1_lvl[m][k] for m in mice])))[0])
        return row

    res = {"mice": mice, "seeds": seeds, "n_reaches": {m: len(gids[m]) for m in mice},
           "M1_level": m1_lvl, "kin_level": kin_lvl, "mus_level": mus_lvl, "nets": {}, "fit": {}}
    for cond, archs in ARCHS.items():
        for tag in archs:
            fit = [st[k]["test_r2"] for k in st if k[0] == cond and k[1] == tag]
            res["fit"][f"{cond}|{tag}"] = dict(mean=float(np.mean(fit)), sd=float(np.std(fit)), n=len(fit))
            res["nets"][f"{cond}|trained|{tag}"] = [evaluate(oof_hidden(cond, tag, s)) for s in seeds]
            if tag != "gru_linear":
                res["nets"][f"{cond}|untrained|{tag}"] = [evaluate(untrained_hidden(cond, tag, s)) for s in seeds]
        print(f"   {cond} done", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    summarise(res)


def med(d, mice, k):
    return float(np.median([d[m][k] for m in mice]))


def summarise(res):
    mice, N = res["mice"], res["nets"]
    unt = lambda k: f"{k.split('|')[0]}|untrained|{UNTR.get(k.split('|')[2], k.split('|')[2])}"  # noqa: E731
    tr_keys = [k for k in N if "|trained|" in k]
    m1v = {k: np.array([res["M1_level"][m][k] for m in mice]) for k in METRICS}
    nS = len(res["seeds"])

    print("\n0  HELD-OUT MUSCLE R2 (v2 reaches only, mean ± sd over seeds x folds)")
    for k, v in res["fit"].items():
        print(f"   {k:22s} {v['mean']:.3f} ± {v['sd']:.3f}  (n={v['n']})")

    print(f"\n1  LEVEL, trained vs untrained ({nS} seeds, Wilcoxon paired by seed, Holm)"
          f"\n   M1: " + "  ".join(f"{MLAB[k]} {med(res['M1_level'], mice, k):.3g}" for k in METRICS)
          + "\n   kinematics: " + "  ".join(f"{MLAB[k]} {med(res['kin_level'], mice, k):.3g}" for k in METRICS)
          + "\n   muscles: " + "  ".join(f"{MLAB[k]} {med(res['mus_level'], mice, k):.3g}" for k in METRICS))
    tests = []
    for k in tr_keys:
        for mk in METRICS:
            a = np.array([np.median(r["level"][mk]) for r in N[k]])
            b = np.array([np.median(r["level"][mk]) for r in N[unt(k)]])
            fa = np.array([np.median(np.abs(np.log(np.abs(r["level"][mk])) - np.log(np.abs(m1v[mk])))) for r in N[k]])
            fb = np.array([np.median(np.abs(np.log(np.abs(r["level"][mk])) - np.log(np.abs(m1v[mk])))) for r in N[unt(k)]])
            kin = med(res["kin_level"], mice, mk)
            fold = lambda x, y: abs(np.log(abs(x)) - np.log(abs(y)))   # noqa: E731
            tests.append(dict(net=k, metric=mk, tr=float(np.median(a)), un=float(np.median(b)),
                              p=float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0,
                              toward_kin=bool(fold(np.median(a), kin) <= fold(np.median(b), kin)),
                              fold_tr=float(np.exp(np.median(fa))), fold_un=float(np.exp(np.median(fb))),
                              p_m1=float(wilcoxon(fa - fb).pvalue) if np.any(fa != fb) else 1.0))
    for t, a_, b_ in zip(tests, holm(np.array([t["p"] for t in tests])), holm(np.array([t["p_m1"] for t in tests]))):
        t["p_holm"], t["p_m1_holm"] = float(a_), float(b_)
        t["verdict"] = "n.s." if a_ >= .05 else ("toward input" if t["toward_kin"] else "beyond input")
        t["m1"] = "n.s." if b_ >= .05 else ("closer" if t["fold_tr"] < t["fold_un"] else "further")
    res["level_tests"] = tests
    for mk in METRICS:
        print(f"\n   {MLAB[mk]}")
        for t in [x for x in tests if x["metric"] == mk]:
            print(f"     {t['net']:26s} untrained {t['un']:8.3g} -> trained {t['tr']:8.3g}  p_holm {t['p_holm']:.1e}"
                  f"  {t['verdict']:13s} | M1 fold x{t['fold_un']:.2f} -> x{t['fold_tr']:.2f} {t['m1']}")
    print("\n   summary per condition: beyond input / toward input / n.s. ; closer to M1 / further")
    for cond in ARCHS:
        T_ = [t for t in tests if t["net"].startswith(cond + "|")]
        print(f"     {CLAB[cond]:18s} {sum(t['verdict'] == 'beyond input' for t in T_):2d} / "
              f"{sum(t['verdict'] == 'toward input' for t in T_):2d} / {sum(t['verdict'] == 'n.s.' for t in T_):2d}"
              f"   ;  closer {sum(t['m1'] == 'closer' for t in T_):2d}  further {sum(t['m1'] == 'further' for t in T_):2d}")

    print("\n   tangling level: median trained network vs M1 range "
          f"{min(m1v['tangling']):.3f}-{max(m1v['tangling']):.3f}")
    for k in tr_keys:
        v = np.array([r["level"]["tangling"] for r in N[k]])
        print(f"     {k:26s} median {np.median(v):.3f}  x{np.median(v) / np.median(m1v['tangling']):.2f} of M1"
              f"   values inside M1 range {np.mean((v >= m1v['tangling'].min()) & (v <= m1v['tangling'].max())):.0%}")

    print("\n   conditions (recurrent archs pooled): median fold-distance from M1")
    per = {}
    for cond in ARCHS:
        rows = [r for t in ("rnn", "gru_linear", "pure_rnn") for r in N[f"{cond}|trained|{t}"]]
        per[cond] = {mk: np.array([np.median(np.abs(np.log(np.abs(r["level"][mk])) - np.log(np.abs(m1v[mk]))))
                                   for r in rows]) for mk in METRICS}
        per[cond]["overall"] = np.mean([per[cond][mk] for mk in METRICS], 0)
    for mk in METRICS + ["overall"]:
        order = sorted(per, key=lambda c: np.median(per[c][mk]))
        print(f"     {MLAB.get(mk, 'Overall'):13s} " + "  <  ".join(
            f"{CLAB[c]} x{np.exp(np.median(per[c][mk])):.2f}" for c in order)
            + f"   (best vs worst p {mannwhitneyu(per[order[0]][mk], per[order[-1]][mk]).pvalue:.1e})")

    print(f"\n2-5  CORRELATIONS WITH M1, mean over {nS} seeds: trained (untrained)  [* trained > untrained p<.05]")
    cols = ["mouse_r_tangling", "mouse_r_r2_skew", "mouse_r_antisym", "reach_Z", "reach_Z2",
            "extremes", "rsa", "rsa_partial", "cca_full", "cca_resid"]
    print(f"   {'network':26s}" + "".join(f"{c.replace('mouse_r_', 'r_'):>16s}" for c in cols))
    corr = {}
    for k in tr_keys:
        corr[k] = {}
        cells = []
        for c in cols:
            a = np.array([r[c] for r in N[k]], float)
            b = np.array([r[c] for r in N[unt(k)]], float)
            p = float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0
            corr[k][c] = dict(trained=float(a.mean()), untrained=float(b.mean()), p=p)
            cells.append(f"{a.mean():+6.3f}({b.mean():+5.2f}){'*' if p < .05 and a.mean() > b.mean() else ' '}")
        print(f"   {k:26s}" + "".join(f"{c:>16s}" for c in cells))
    ch = sum(2 * max(1, int(round(.2 * n))) ** 2 / n for n in res["n_reaches"].values())
    print(f"   extremes chance {ch:.2f}; extremes significant per seed: " + "  ".join(
        f"{k.split('|')[0]}/{ALAB[k.split('|')[2]]} {sum(r['extremes_p'] < .05 for r in N[k])}/{nS}" for k in tr_keys))
    res["corr_tests"] = corr
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
