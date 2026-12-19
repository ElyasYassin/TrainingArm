"""
paper13_trajectory_figure.py -- M1 top PCs vs networks and sensory inputs, current (kinfix) networks.
Kinfix version of explore_trajectories_figure.py (which used the older reviewed nets).

Per mouse: reach-averaged trajectory of each system, top-6 PCs (unit norm), rotated onto that mouse's
M1 by orthogonal Procrustes and shown in M1's PC1-PC2 plane. sim = Procrustes similarity to M1
(1 = identical shape up to rotation). Kinematics = the 14 network inputs; no proprioception.
Stats over all 13 mice x 20 seeds; plots show 5 seeds.
Run: cd scripts/mouse_data && python paper13_trajectory_figure.py [delay=50]
 -> images/final_figures/mouse_trajectories[_d<delay>].png/.pdf (+ _all_mice), paper13_trajectory_<d>.log/.pkl
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
D = int(sys.argv[1]) if len(sys.argv) > 1 else 50
sys.argv = [sys.argv[0], f"--delays={D}"]
import paper13_analysis as P  # noqa: E402
import arch_common  # noqa: E402
from arch_rotation_corr import resample  # noqa: E402
from tangling_compare import rangenorm  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K = 6
N_PLOT = 5
OUT = HERE.parent / "images" / "final_figures" / ("mouse_trajectories" + ("" if D == 50 else f"_d{D}"))
NETS = [("rnn", True, "GRU", "#1f77b4"), ("rnn", False, "GRU untrained", "#9ecae1"),
        ("lstm", True, "LSTM", "#238b45"), ("pure_rnn", True, "Vanilla RNN", "#7b5ea7"),
        ("mlp", True, "MLP", "#e6730f")]
DATA = [("Kinematics", "#555555"), ("Muscles", "#8c510a")]
M1C = "#b2182b"


def embed(A):
    X = A - A.mean(0)
    Z = X @ np.linalg.svd(X, full_matrices=False)[2][:K].T
    return Z / np.linalg.norm(Z)


def psim(A, B):
    return float(np.sum(np.linalg.svd(A.T @ B, compute_uv=False)))


def align(B, A):
    return B @ orthogonal_procrustes(B, A)[0]


keep, _ = P.screened()
mice = sorted({p.name for p in P.NEW.iterdir() if p.is_dir()} - P.DROP, key=int)
arch_common.SIM_DIR = P.NEW
bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
scaler = pickle.load(open(P.CK / "scaler.pkl", "rb"))
S = {}
for m in mice:
    Cs = P.m1_counts(m, sets[m]); ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
    S[("M1", m)] = [embed(np.mean([P.fast_resample(gaussian_filter1d(C[:, ku] / P.BIN, P.SIG_BINS, axis=0)) for C in Cs], 0))]
    k18 = np.mean([resample(bm[m][g][0]) for g in sets[m]], 0)
    S[("Kinematics", m)] = [embed(rangenorm(k18[:, P.KEEP_COLS]))]
    S[("Muscles", m)] = [embed(rangenorm(np.mean([resample(bm[m][g][1]) for g in sets[m]], 0)))]
X = {m: np.stack([scaler.transform(bm[m][g][0][:, P.KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}
for tag, tr, lab, _ in NETS:
    for m in mice:
        S[(lab, m)] = []
    for s in P.SEEDS:
        net = P.build(tag, D, s, tr, len(P.KEEP_COLS))
        for m in mice:
            H, _ = P.run_net(net, tag, D, X[m])
            S[(lab, m)].append(embed(rangenorm(np.mean([resample(h) for h in H], 0))))
    print("  ran", lab, flush=True)

names = [lab for _, _, lab, _ in NETS] + [n for n, _ in DATA]
sim = {(n, m): np.array([psim(S[("M1", m)][0], B) for B in S[(n, m)]]) for n in names for m in mice}
pm = {n: np.array([sim[(n, m)].mean() for m in mice]) for n in names}
print(f"\nDelay {D} ms. Procrustes similarity to the same mouse's M1 (top-{K} PCs), median over 13 mice "
      f"(nets: mean over 20 seeds per mouse)")
for n in names:
    print(f"  {n:14s} {np.median(pm[n]):.3f}  [{pm[n].min():.3f}-{pm[n].max():.3f}]")
print("\nPaired over mice (Wilcoxon), trained GRU vs ...")
for n in names:
    if n == "GRU":
        continue
    w = wilcoxon(pm["GRU"], pm[n])
    print(f"  GRU > {n:14s} {int(np.sum(pm['GRU'] > pm[n]))}/13 mice, p {w.pvalue:.4f}")
# mouse-specificity: is a net closer to its own mouse's M1 than to other mice's M1?
print("\nOwn-mouse vs other-mouse M1 (mean similarity; p = permutation over mice)")
rng = np.random.default_rng(0)
for n in names:
    Mx = np.array([[np.mean([psim(S[("M1", a)][0], B) for B in S[(n, b)][:N_PLOT]]) for b in mice] for a in mice])
    own = np.mean(np.diag(Mx)); oth = Mx[~np.eye(13, dtype=bool)].mean()
    null = [np.mean(Mx[np.arange(13), rng.permutation(13)]) for _ in range(2000)]
    print(f"  {n:14s} own {own:.3f} other {oth:.3f}  p {(1 + np.sum(np.array(null) >= own)) / 2001:.3f}")
pickle.dump(dict(mice=mice, sim=sim, pm=pm), open(HERE / f"paper13_trajectory_{D}.pkl", "wb"))

# ------------------------------------------------------------------ figure 1: example mice
cols = [("M1", M1C)] + [(lab, c) for _, _, lab, c in NETS] + DATA
order = sorted(mice, key=lambda m: -pm["GRU"][mice.index(m)])
ex = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
fig, axes = plt.subplots(len(ex), len(cols), figsize=(1.75 * len(cols), 1.85 * len(ex) + .5))
for i, m in enumerate(ex):
    A = S[("M1", m)][0]
    for j, (n, c) in enumerate(cols):
        ax = axes[i, j]
        if n != "M1":
            ax.plot(A[:, 0], A[:, 1], color=M1C, lw=.9, ls="--", alpha=.45)
        for B in S[(n, m)][:N_PLOT]:
            Z = B if n == "M1" else align(B, A)
            ax.plot(Z[:, 0], Z[:, 1], color=c, lw=1.6 if len(S[(n, m)]) == 1 else .9, alpha=.9)
            ax.plot(Z[0, 0], Z[0, 1], "o", color=c, ms=2.8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", "datalim")
        for sp in ax.spines.values():
            sp.set_color("#cccccc")
        if n != "M1":
            ax.text(.97, .03, f"{sim[(n, m)].mean():.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        if i == 0:
            ax.set_title(n if n == "M1" else f"{n}\n(median {np.median(pm[n]):.2f})", fontsize=8, color=c)
        if j == 0:
            ax.set_ylabel(f"M{m} ({len(sets[m])} reaches)", fontsize=7.5)
fig.suptitle(f"Reach-averaged population trajectories, feedback delay {D} ms. Each system's top-6 PCs are rotated onto the "
             f"same mouse's M1 and shown in M1's PC1-PC2 plane.\nRed dashed = M1; dot = movement onset; network lines = "
             f"{N_PLOT} seeds; number = similarity to M1 (1 = identical shape). Rows: mice ordered by GRU similarity.",
             fontsize=7.5, y=.995)
plt.tight_layout(rect=(0, 0, 1, .955))
fig.savefig(str(OUT) + ".png", dpi=220); fig.savefig(str(OUT) + ".pdf"); plt.close(fig)

# ------------------------------------------------------------------ figure 2: all mice, PC1-3 over time
tt = np.linspace(0, 1000 / 3, 50)
fig, axes = plt.subplots(3, len(mice), figsize=(1.6 * len(mice), 4.8), sharex=True)
for j, m in enumerate(mice):
    A = S[("M1", m)][0]
    tr = np.mean([align(B, A) for B in S[("GRU", m)]], 0)
    un = np.mean([align(B, A) for B in S[("GRU untrained", m)]], 0)
    kn = align(S[("Kinematics", m)][0], A)
    for k in range(3):
        ax = axes[k, j]
        ax.plot(tt, A[:, k], color=M1C, lw=1.7, label="M1")
        ax.plot(tt, tr[:, k], color="#1f77b4", lw=1.2, label="GRU trained")
        ax.plot(tt, un[:, k], color="#9ecae1", lw=1, ls="--", label="GRU untrained")
        ax.plot(tt, kn[:, k], color="#555555", lw=.9, ls=":", label="Kinematics")
        ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(False)
        if k == 0:
            ax.set_title(f"M{m} ({len(sets[m])})", fontsize=7)
        if j == 0:
            ax.set_ylabel(f"M1 PC{k + 1}", fontsize=8)
        if k == 2:
            ax.set_xlabel("ms", fontsize=7); ax.tick_params(labelsize=6)
h, lb = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lb, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, .96), ncol=4)
fig.suptitle(f"All 13 mice: M1's top-3 PCs over the reach vs GRU (mean of 20 seeds) and kinematics, each rotated onto M1 "
             f"(delay {D} ms)", fontsize=9, y=.995)
plt.tight_layout(rect=(0, 0, 1, .90))
fig.savefig(str(OUT) + "_all_mice.png", dpi=200); plt.close(fig)
print("\nexamples:", ex, "\nwrote", str(OUT) + ".png")
