"""
pc_tangling_split.py -- do networks track M1's top PCs better for low-tangling reaches than for high-tangling ones?
(professor's suggestion, 2026-12-04). Same similarity as paper13_trajectory_figure.py: reach-averaged trajectory,
top-6 PCs (unit norm), orthogonal-Procrustes similarity to the same reaches' averaged M1 (1 = identical shape).

A. Across mice: per-mouse similarity (GRU, mean over 20 seeds) vs M1 tangling / network tangling (Spearman, and
   partial given reach count).
B. Within mouse: split each mouse's reaches into a low- and a high-tangling half by
     kin   per-reach tangling of the 14 network inputs (independent of M1 and of the net)
     net   per-reach tangling of the network's hidden trajectory
     m1    per-reach M1 tangling (noisy: single-reach spike counts)
   Average M1 and the network within each half, similarity low half minus high half, mean over 13 mice.
   Null: 200 random half-splits per mouse (same half sizes) -> p.
Nets: trained GRU (rnn), untrained GRU, trained MLP; delays 25, 50; 20 seeds.
Writes ../../results/11_population_trajectories/pc_tangling_split/report.txt, .pkl, .png
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, rankdata

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "results" / "11_population_trajectories" / "pc_tangling_split"; OUT.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0], "--delays=50"]
import paper13_analysis as P  # noqa: E402
import arch_common  # noqa: E402
from arch_rotation_corr import resample  # noqa: E402
from tangling_compare import rangenorm  # noqa: E402

K, NNULL = 6, 200
rng = np.random.default_rng(1204)
raw = pickle.load(open(HERE / "paper13_raw.pkl", "rb"))
mice = [str(m) for m in raw["mice"]]
keep, _ = P.screened()
arch_common.SIM_DIR = P.NEW
bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
nr = np.array([len(sets[m]) for m in mice])
scaler = pickle.load(open(P.CK / "scaler.pkl", "rb"))
X = {m: np.stack([scaler.transform(bm[m][g][0][:, P.KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}
M1T = np.array([raw["sys"][m]["M1"] for m in mice])


def embed(A):
    Z = A - A.mean(0)
    Z = Z @ svd(Z, full_matrices=False)[2][:K].T
    return Z / np.linalg.norm(Z)


def psim(A, B):
    return float(np.sum(svd(A.T @ B, compute_uv=False)))


def partial(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return spearmanr(res(rx), res(ry))[0]


# per-reach M1 rates (time-resampled) and kinematics
M1R, KIN = {}, {}
for m in mice:
    Cs = P.m1_counts(m, sets[m]); ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
    M1R[m] = np.stack([P.fast_resample(gaussian_filter1d(C[:, ku] / P.BIN, P.SIG_BINS, axis=0)) for C in Cs])
    KIN[m] = np.stack([resample(x) for x in X[m]])
SPLIT_KIN = {m: np.array([P.tang(rangenorm(k)) for k in KIN[m]]) for m in mice}
SPLIT_M1 = {m: np.array([P.tang(r, True) for r in M1R[m]]) for m in mice}
print("per-reach split scores ready", flush=True)


def halves(score):
    o = np.argsort(score); h = len(o) // 2
    return o[:h], o[len(o) - h:]                      # equal sizes (middle reach dropped if odd)


def sim_half(m, H, ix):
    """mean over seeds of similarity between averaged M1 and averaged net on reaches ix; H (S, n, T, U)"""
    A = embed(M1R[m][ix].mean(0))
    return np.mean([psim(A, embed(rangenorm(Hs[ix].mean(0)))) for Hs in H])


NETS = [("rnn", True, "GRU"), ("rnn", False, "GRU untrained"), ("mlp", True, "MLP")]
res, lines = {}, []
for D in (25, 50):
    for tag, tr, lab in NETS:
        H = {m: [] for m in mice}
        for s in P.SEEDS:
            net = P.build(tag, D, s, tr, 14)
            for m in mice:
                H[m].append(np.stack([resample(h) for h in P.run_net(net, tag, D, X[m])[0]]))
        H = {m: np.stack(v) for m, v in H.items()}                           # (S, n, T, U)
        full = np.array([sim_half(m, H[m], np.arange(nr[i])) for i, m in enumerate(mice)])
        nettang = np.array([np.median([P.tang(rangenorm(Hs.mean(0))) for Hs in H[m]]) for m in mice])
        split_net = {m: np.median([[P.tang(rangenorm(h)) for h in Hs] for Hs in H[m]], 0) for m in mice}
        R = dict(full=full, nettang=nettang)
        lines.append(f"\n===== delay {D} ms, {lab} (20 seeds) =====")
        lines.append(f"A. across mice: similarity median {np.median(full):.3f}; vs M1 tangling rho {spearmanr(full, M1T)[0]:+.2f} "
                     f"(p {spearmanr(full, M1T)[1]:.3f}, partial|reach count {partial(full, M1T, nr):+.2f}); "
                     f"vs net tangling rho {spearmanr(full, nettang)[0]:+.2f} (p {spearmanr(full, nettang)[1]:.3f}); "
                     f"vs reach count rho {spearmanr(full, nr)[0]:+.2f}")
        for crit, SC in (("kin", SPLIT_KIN), ("net", split_net), ("m1", SPLIT_M1)):
            d_real, d_null = [], []
            for i, m in enumerate(mice):
                lo, hi = halves(SC[m])
                d_real.append(sim_half(m, H[m], lo) - sim_half(m, H[m], hi))
                h = len(lo); nd = []
                for _ in range(NNULL):
                    p = rng.permutation(nr[i]); nd.append(sim_half(m, H[m], p[:h]) - sim_half(m, H[m], p[h:2 * h]))
                d_null.append(nd)
            d_real = np.array(d_real); d_null = np.array(d_null)               # (13,), (13, NNULL)
            o = d_real.mean(); nl = d_null.mean(0)
            p_hi = (1 + np.sum(nl >= o)) / (1 + NNULL)
            R[crit] = (d_real, d_null)
            lines.append(f"B. split by {crit:3s} tangling: similarity low half - high half = {o:+.3f} "
                         f"(low better in {int(np.sum(d_real > 0))}/13 mice); random-split null {np.median(nl):+.3f}, p(low > high) {p_hi:.3f}")
        res[(D, lab)] = R
        print("\n".join(lines[-5:]), flush=True)
        pickle.dump(dict(res=res, mice=mice), open(OUT / "pc_tangling_split.pkl", "wb"))
(OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# figure: per-mouse low-minus-high differences vs random-split null
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
COL = {"GRU": "#257de0", "GRU untrained": "#9ecae1", "MLP": "#f2a600"}
for i, D in enumerate((25, 50)):
    for j, crit in enumerate(("kin", "net", "m1")):
        a = ax[i, j]
        for k, (_, _, lab) in enumerate(NETS):
            dr, dn = res[(D, lab)][crit]
            v = a.violinplot(dn.mean(0), [k], widths=.7, showextrema=False)
            for b in v["bodies"]:
                b.set_facecolor("#d4d4d4"); b.set_alpha(1)
            a.scatter(k + (np.random.default_rng(k).random(13) - .5) * .25, dr, s=10, color=COL[lab], alpha=.6)
            a.scatter([k], [dr.mean()], marker="D", s=45, color=COL[lab], edgecolor="#1f1f1f", zorder=3)
            p = (1 + np.sum(dn.mean(0) >= dr.mean())) / (1 + dn.shape[1])
            a.text(k, .3, f"p={p:.3f}".replace("0.", "."), ha="center", fontsize=7, fontweight="bold" if p < .05 else None)
        a.axhline(0, color="#6b6b6b", lw=.6); a.set_xticks(range(3)); a.set_xticklabels([n[2] for n in NETS])
        a.set_ylim(-.35, .35)
        a.set_title(f"{D} ms — split by {dict(kin='kinematic', net='network', m1='M1')[crit]} tangling", loc="left")
        if j == 0:
            a.set_ylabel("PC similarity: low-tangling half − high")
fig.suptitle("Do networks match M1's top PCs better on low-tangling reaches? (dots = mice, ◆ = mean, grey = random splits)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "pc_tangling_split.png", dpi=170)
print("wrote", OUT, flush=True)
