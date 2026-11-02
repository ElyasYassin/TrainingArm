"""
m1_rsa_cca.py
=============
Two population-level comparisons of networks with M1, for every condition and
architecture, trained vs untrained, with kinematics as the input reference.

Data per mouse (6 mice, 203 v2 reaches, onset + 1/3 s, 50 points per reach):
    M1         raw smoothed rates, units >= 1 spike/reach, soft-normalised
               (rate / (range + 5 Hz), Russo)
    network    hidden states per reach, range-normalised per unit
    kinematics the reach's 18-dim input, range-normalised
Residual = each reach minus the mouse's mean trajectory (removes the shared
time course, leaving what is specific to each reach).

1  REACH-TO-REACH STRUCTURE (RSA)
   Per mouse: each reach's residual trajectory (top-10 PCs, flattened over
   time); dissimilarity between every pair of reaches = 1 - Pearson r. RDMs for
   M1, network, kinematics. Score = Spearman between the M1 and network RDM
   upper triangles, and the PARTIAL Spearman controlling for the kinematics RDM
   (does the network share M1's reach structure beyond what the movement
   explains?). Mean over mice (Fisher z).
   M1 ceiling: units split in half, RDM-vs-RDM Spearman between halves.

2  SHARED SUBSPACE (cross-validated CCA)
   Per mouse: samples = reach x time; top-10 PCs of M1 and of the network
   (fitted on training reaches); CCA on training reaches, canonical
   correlations evaluated on held-out reaches (5-fold by reach). Score = mean
   of the top-3 held-out canonical correlations. Run on full trajectories and
   on residuals. Null: same pipeline with the network's reaches shuffled
   relative to M1's (reach-label mismatch).

Across seeds: mean score, trained vs untrained (Wilcoxon paired by seed), and
the kinematics score as reference; Holm over all trained-vs-untrained tests.

Output: m1_rsa_cca.json
Run:    cd scripts/mouse_data && conda run -n myosuite python m1_rsa_cca.py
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

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, CONDS, CLAB, rangenorm, inputs_for   # noqa: E402
from metrics_vs_untrained import holm, ALAB                            # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
NPC, NCC, NFOLD, NSPLIT = 10, 3, 5, 20
OUT = HERE / "m1_rsa_cca.json"
rng = np.random.default_rng(91)


# ------------------------------------------------------------------ helpers
def unitnorm(R):
    """R: (n_reach, T, D) -> per-unit range normalisation over all reaches/time."""
    flat = R.reshape(-1, R.shape[-1])
    r = flat.max(0) - flat.min(0)
    keep = r > 1e-9
    return R[..., keep] / r[keep]


def residual(R):
    return R - R.mean(0, keepdims=True)


def rdm(R):
    """(n, T, D) residual trajectories -> condensed 1 - r between reaches."""
    n = len(R)
    X = R.reshape(n * R.shape[1], -1)
    X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = (X @ Vt[:NPC].T).reshape(n, -1)
    C = np.corrcoef(P)
    return 1 - C[np.triu_indices(n, 1)]


def partial_spearman(a, b, c):
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)          # noqa: E731
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def pcs(train, test, k=NPC):
    mu = train.mean(0)
    _, _, Vt = np.linalg.svd(train - mu, full_matrices=False)
    return (train - mu) @ Vt[:k].T, (test - mu) @ Vt[:k].T


def cca_fit(X, Y, reg=1e-3):
    def wh(A):
        C = np.cov(A, rowvar=False) + reg * np.eye(A.shape[1])
        w, V = np.linalg.eigh(C)
        return V @ np.diag(w ** -.5) @ V.T
    Wx, Wy = wh(X), wh(Y)
    Cxy = (X - X.mean(0)).T @ (Y - Y.mean(0)) / (len(X) - 1)
    U, _, Vt = np.linalg.svd(Wx @ Cxy @ Wy)
    return Wx @ U[:, :NCC], Wy @ Vt.T[:, :NCC], X.mean(0), Y.mean(0)


def cv_cca(A, B, perm=None):
    """A, B: (n_reach, T, D). Held-out mean of top-NCC canonical correlations."""
    n = len(A)
    if perm is not None:
        B = B[perm]
    folds = np.array_split(rng.permutation(n), min(NFOLD, n))
    out = []
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        a_tr, a_te = pcs(A[tr].reshape(-1, A.shape[-1]), A[f].reshape(-1, A.shape[-1]))
        b_tr, b_te = pcs(B[tr].reshape(-1, B.shape[-1]), B[f].reshape(-1, B.shape[-1]))
        wa, wb, ma, mb = cca_fit(a_tr, b_tr)
        u, v = (a_te - ma) @ wa, (b_te - mb) @ wb
        out.append(np.mean([abs(np.corrcoef(u[:, i], v[:, i])[0, 1]) for i in range(NCC)]))
    return float(np.mean(out))


def mean_fisher(rs):
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -.999, .999)))))


# ------------------------------------------------------------------ main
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
    KIN = {m: unitnorm(np.stack([resample(bm[m][g][2]) for g in gids[m]])) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm

    M1 = {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        R = np.stack([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku] for C in Cs])
        rngu = R.reshape(-1, R.shape[-1])
        M1[m] = R / (rngu.max(0) - rngu.min(0) + 5.0)

    rdm_m1 = {m: rdm(residual(M1[m])) for m in mice}
    rdm_kin = {m: rdm(residual(KIN[m])) for m in mice}
    perms = {m: rng.permutation(len(gids[m])) for m in mice}

    # M1 ceilings / kinematics reference
    ceil = []
    for _ in range(NSPLIT):
        rs = []
        for m in mice:
            p = rng.permutation(M1[m].shape[-1])
            h1, h2 = p[: len(p) // 2], p[len(p) // 2:]
            rs.append(spearmanr(rdm(residual(M1[m][..., h1])), rdm(residual(M1[m][..., h2]))).correlation)
        ceil.append(mean_fisher(rs))
    res = {"mice": mice, "rsa_m1_split_half": float(np.median(ceil)),
           "kin": dict(rsa=mean_fisher([spearmanr(rdm_m1[m], rdm_kin[m]).correlation for m in mice]),
                       cca_full=float(np.mean([cv_cca(M1[m], KIN[m]) for m in mice])),
                       cca_resid=float(np.mean([cv_cca(residual(M1[m]), residual(KIN[m])) for m in mice])),
                       cca_full_shuf=float(np.mean([cv_cca(M1[m], KIN[m], perms[m]) for m in mice])),
                       cca_resid_shuf=float(np.mean([cv_cca(residual(M1[m]), residual(KIN[m]), perms[m])
                                                     for m in mice]))),
           "nets": {}}
    print(f"M1 RSA split-half ceiling {res['rsa_m1_split_half']:+.3f}")
    print("kinematics vs M1: " + "  ".join(f"{k} {v:.3f}" for k, v in res["kin"].items()), flush=True)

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
                    rsa, prsa, cf, cr, cfs, crs = [], [], [], [], [], []
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            h = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        H = unitnorm(np.stack([resample(x) for x in h[:, off:]]))
                        rn = rdm(residual(H))
                        rsa.append(spearmanr(rdm_m1[m], rn).correlation)
                        prsa.append(partial_spearman(rdm_m1[m], rn, rdm_kin[m]))
                        cf.append(cv_cca(M1[m], H))
                        cr.append(cv_cca(residual(M1[m]), residual(H)))
                        cfs.append(cv_cca(M1[m], H, perms[m]))
                        crs.append(cv_cca(residual(M1[m]), residual(H), perms[m]))
                    rows.append(dict(rsa=mean_fisher(rsa), rsa_partial=mean_fisher(prsa),
                                     cca_full=float(np.mean(cf)), cca_resid=float(np.mean(cr)),
                                     cca_full_shuf=float(np.mean(cfs)), cca_resid_shuf=float(np.mean(crs))))
                key = f"{cond}|{'trained' if trained else 'untrained'}|{tag}"
                res["nets"][key] = {k: [r[k] for r in rows] for k in rows[0]}
            print(f"   {cond} done", flush=True)

    SC = ["rsa", "rsa_partial", "cca_full", "cca_resid"]
    tests = []
    for key, d in res["nets"].items():
        cond, st, tag = key.split("|")
        if st != "trained":
            continue
        u = res["nets"][f"{cond}|untrained|{'rnn' if tag == 'gru_linear' else tag}"]
        for sc in SC:
            a, b = np.array(d[sc]), np.array(u[sc])
            tests.append(dict(net=key, score=sc, trained=float(a.mean()), untrained=float(b.mean()),
                              p=float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0))
    for t, pa in zip(tests, holm(np.array([t["p"] for t in tests]))):
        t["p_holm"] = float(pa)
    res["tests"] = tests
    json.dump(res, OUT.open("w"), indent=1)

    print(f"\n{'network':30s}" + "".join(f"{s:>24s}" for s in SC) + f"{'cca shuf full/resid':>22s}")
    for key, d in res["nets"].items():
        if "|trained|" not in key:
            continue
        row = {t["score"]: t for t in tests if t["net"] == key}
        print(f"{key:30s}" + "".join(
            f"{row[s]['trained']:8.3f} vs {row[s]['untrained']:6.3f}"
            f"{' ↑' if row[s]['p_holm'] < .05 and row[s]['trained'] > row[s]['untrained'] else ' ↓' if row[s]['p_holm'] < .05 else '  '}    "
            for s in SC) + f"{np.mean(d['cca_full_shuf']):10.3f} /{np.mean(d['cca_resid_shuf']):6.3f}")
    print(f"\nreference -- kinematics vs M1: RSA {res['kin']['rsa']:+.3f}, CCA full {res['kin']['cca_full']:.3f} "
          f"(shuf {res['kin']['cca_full_shuf']:.3f}), resid {res['kin']['cca_resid']:.3f} "
          f"(shuf {res['kin']['cca_resid_shuf']:.3f}); M1 RSA ceiling {res['rsa_m1_split_half']:+.3f}")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
