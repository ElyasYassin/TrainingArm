"""
pooled_reach_tangling.py
========================
Per-reach tangling correlation with M1, POOLED over all reaches of the 6 mice
(203 v2 reaches) instead of within mouse or across 6 mouse averages.

Per network seed: Spearman rho over all reaches between M1 per-reach tangling
and network per-reach tangling. Decomposed into
  pooled   - raw values over all reaches (within + between mouse)
  within   - values ranked within each mouse first (pure reach-to-reach)
  partial  - pooled, controlling for kinematics per-reach tangling
M1 per reach at default and 2x smoothing.
References: kinematics and muscles per-reach tangling vs M1; M1 split-half
ceiling (units halved, 20 splits).

Networks: delay 50 (focus), plus kin-driven, delay 25 and cue-only for context.
  original  - 20 seeds, trained on all reaches (arch_*_seed*.pt)
  heldout   - 5 seeds, v2-only CV, out-of-fold hidden states (cv_v2_hidden)
each with untrained counterparts (same init). Trained vs untrained: Wilcoxon
paired by seed. Single-seed p: permutation over reaches (2000).

Output: pooled_reach_tangling.json
Run:    cd scripts/mouse_data && conda run -n myosuite python pooled_reach_tangling.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, rankdata, wilcoxon
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, CONDS, rangenorm, inputs_for         # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from m1_rsa_cca import partial_spearman                                # noqa: E402
from cv_v2_train import load_v2, K_FOLD, HDIR, STATE                   # noqa: E402
from cv_oof import folds_by_mouse, hidden                              # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
COND_USE = ["fb50only", "kin", "fb25only", "cue"]
UNTR = {"gru_linear": "rnn"}
N_PERM, N_SPLIT = 2000, 20
T = lambda A: tangling(A, 6, 0.1, "median")                             # noqa: E731
OUT = HERE / "pooled_reach_tangling.json"
rng = np.random.default_rng(7)


def within_rank(v, mo):
    out = np.empty(len(v))
    for m in np.unique(mo):
        i = mo == m
        out[i] = (rankdata(v[i]) - .5) / i.sum()
    return out


def stats(m1, net, kin, mo):
    """rho pooled / within / partial for one network seed vs one M1 version"""
    rp = spearmanr(m1, net).correlation
    rw = spearmanr(within_rank(m1, mo), within_rank(net, mo)).correlation
    pr = partial_spearman(m1, net, kin)
    null = np.array([spearmanr(m1, rng.permutation(net)).correlation for _ in range(N_PERM)])
    return dict(pooled=float(rp), within=float(rw), partial=float(pr),
                p_pooled=float((1 + np.sum(null >= rp)) / (1 + N_PERM)))


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {}))
            for m in mice}
    del al, wk
    order = [(m, g) for m in mice for g in gids[m]]
    mo = np.array([int(m) for m, _ in order])
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    # M1 per reach (default + 2x smoothing) and split-half ceiling
    m1, ceil = {}, {}
    for lab, sig in (("default", SIG_BINS), ("smooth2", 2 * SIG_BINS)):
        R = {}
        for m in mice:
            Cs = m1_counts(m, gids[m])
            ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
            R[m] = [fast_resample(gaussian_filter1d(C / BIN, sig, axis=0))[:, ku] for C in Cs]
        m1[lab] = np.concatenate([[T(r) for r in R[m]] for m in mice])
        cp, cw = [], []
        for _ in range(N_SPLIT):
            A, B = [], []
            for m in mice:
                p = rng.permutation(R[m][0].shape[1])
                h1, h2 = p[: len(p) // 2], p[len(p) // 2:]
                A += [T(r[:, h1]) for r in R[m]]
                B += [T(r[:, h2]) for r in R[m]]
            A, B = np.array(A), np.array(B)
            cp.append(spearmanr(A, B).correlation)
            cw.append(spearmanr(within_rank(A, mo), within_rank(B, mo)).correlation)
        ceil[lab] = dict(pooled=float(np.mean(cp)), within=float(np.mean(cw)))
    kin = np.array([T(rangenorm(resample(bm[m][g][2]))) for m, g in order])
    mus = np.array([T(rangenorm(resample(bm[m][g][1]))) for m, g in order])

    res = {"mice": mice, "n": len(order), "ceiling": ceil, "refs": {}, "nets": {}}
    for lab in m1:
        res["refs"][lab] = {"kinematics": dict(pooled=float(spearmanr(m1[lab], kin).correlation),
                                               within=float(spearmanr(within_rank(m1[lab], mo),
                                                                      within_rank(kin, mo)).correlation)),
                            "muscles": dict(pooled=float(spearmanr(m1[lab], mus).correlation),
                                            within=float(spearmanr(within_rank(m1[lab], mo),
                                                                   within_rank(mus, mo)).correlation))}
    print(f"n reaches {len(order)}; M1 split-half ceiling {ceil}")
    print(f"refs {res['refs']}", flush=True)

    def score(tv):
        return {lab: stats(m1[lab], tv, kin, mo) for lab in m1}

    # ---------- original 20-seed networks (global v2 scaler)
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xo = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    for cond, prefix, archs in CONDS:
        if cond not in COND_USE:
            continue
        for trained in (True, False):
            for tag in archs:
                if not trained and tag in UNTR:
                    continue
                rows = []
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, _ = inputs_for(cond, Xo[mice[0]][:1])
                    net = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        net.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                       map_location=DEVICE, weights_only=True))
                    net.eval()
                    tv = []
                    for m in mice:
                        U, off = inputs_for(cond, Xo[m])
                        with torch.no_grad():
                            H = hidden(net, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
                        tv += [T(rangenorm(resample(h))) for h in H]
                    rows.append(dict(seed=s, **score(np.array(tv))))
                res["nets"][f"original|{cond}|{'trained' if trained else 'untrained'}|{tag}"] = rows
        print(f"   original {cond} done", flush=True)

    # ---------- held-out v2 networks (5 seeds, fold scalers)
    st = pickle.load(open(STATE, "rb"))
    hseeds = [s for s in SEEDS if any(k[2] == s for k in st)]
    gids_v2, mouse_of, Xraw, _ = load_v2()
    fold = folds_by_mouse(mouse_of, K_FOLD)
    idx = {g: i for i, g in enumerate(gids_v2)}
    fidx = np.array([fold[g] for g in gids_v2])
    sc = {f: StandardScaler().fit(np.concatenate([Xraw[i] for i in np.where(fidx != f)[0]]))
          for f in range(K_FOLD)}
    Xh = {m: np.stack([sc[fold[g]].transform(Xraw[idx[g]]).astype(np.float32) for g in gids[m]])
          for m in mice}
    for cond, _, archs in CONDS:
        if cond not in COND_USE:
            continue
        for tag in archs:
            rows_t, rows_u = [], []
            for s in hseeds:
                H = {}
                for f in range(K_FOLD):
                    z = np.load(HDIR / f"{cond}_{tag}_s{s}_f{f}.npz")
                    for g, h in zip(z["gids"], z["H"]):
                        H[int(g)] = h.astype(np.float32)
                rows_t.append(dict(seed=s, **score(np.array([T(rangenorm(H[g])) for _, g in order]))))
                if tag in UNTR:
                    continue
                torch.manual_seed(s)
                np.random.seed(s)
                U0, _ = inputs_for(cond, Xh[mice[0]][:1])
                net = CLS[tag](U0.shape[-1], Mo).to(DEVICE).eval()
                tv = []
                for m in mice:
                    U, off = inputs_for(cond, Xh[m])
                    with torch.no_grad():
                        Hm = hidden(net, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
                    tv += [T(rangenorm(resample(h))) for h in Hm]
                rows_u.append(dict(seed=s, **score(np.array(tv))))
            res["nets"][f"heldout|{cond}|trained|{tag}"] = rows_t
            if rows_u:
                res["nets"][f"heldout|{cond}|untrained|{tag}"] = rows_u
        print(f"   heldout {cond} done", flush=True)

    json.dump(res, OUT.open("w"), indent=1)
    report(res)


def report(res):
    print(f"\nPOOLED per-reach tangling vs M1 over {res['n']} reaches")
    for lab in ("default", "smooth2"):
        c, r = res["ceiling"][lab], res["refs"][lab]
        print(f"\n=== M1 {lab}   ceiling pooled {c['pooled']:+.3f} within {c['within']:+.3f}"
              f"   | kinematics pooled {r['kinematics']['pooled']:+.3f} within {r['kinematics']['within']:+.3f}"
              f"   | muscles pooled {r['muscles']['pooled']:+.3f} within {r['muscles']['within']:+.3f}")
        print(f"   {'network':36s}{'pooled':>9s}{'untr':>8s}{'p_tr>un':>9s}{'sig/seeds':>11s}"
              f"{'within':>9s}{'untr':>8s}{'partial':>9s}{'untr':>8s}")
        for key, rows in res["nets"].items():
            src, cond, tr, tag = key.split("|")
            if tr != "trained":
                continue
            u = res["nets"].get(f"{src}|{cond}|untrained|{UNTR.get(tag, tag)}")
            g = lambda rr, k: np.array([x[lab][k] for x in rr])           # noqa: E731
            a, b = g(rows, "pooled"), g(u, "pooled")
            p = wilcoxon(a - b).pvalue if len(a) == len(b) and np.any(a != b) else np.nan
            nsig = int(np.sum(g(rows, "p_pooled") < .05))
            print(f"   {key:36s}{a.mean():+9.3f}{b.mean():+8.3f}{p:9.3f}{nsig:>6d}/{len(rows):<4d}"
                  f"{g(rows, 'within').mean():+9.3f}{g(u, 'within').mean():+8.3f}"
                  f"{g(rows, 'partial').mean():+9.3f}{g(u, 'partial').mean():+8.3f}")


if __name__ == "__main__":
    main()
