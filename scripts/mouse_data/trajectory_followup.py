"""
trajectory_followup.py -- follow-up to paper13_trajectory_figure.py (Mazen's questions, 2026-12-09).

Same processing as paper13_trajectory_figure.py (per mouse, reach-averaged, top-K PCs, unit Frobenius
norm, orthogonal Procrustes onto M1; similarity = sum of singular values of A'B = 1 for identical shape).
  1. trained GRU and trained MLP (20 seeds) shown next to M1, PCs 1-3 AND PCs 4-6 (K = 6), plus K = 10.
  2. per-PC capture: correlation over time between M1 PC k and the aligned system's PC k, k = 1..10,
     with M1's variance explained per PC.
  3. which inputs resemble M1: each kinematic / proprioceptive / muscle group separately.
     Groups have different dimensionality, so they are compared at K = 3 (every group has >= 3 dims)
     and, for groups with >= 6 dims, at K = 6.
  4. baselines: spike-time-shuffled M1 is not used here (noise floor of the similarity is set instead by
     phase-randomised M1 = same power spectrum per PC, random temporal structure) and other mice's M1.
Run: cd scripts/mouse_data && python trajectory_followup.py   [delay 50]
 -> images/final_figures/followup_trajectories/*.png, trajectory_followup_50.{log,pkl}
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
D = 50
sys.argv = [sys.argv[0], f"--delays={D}"]
import paper13_analysis as P  # noqa: E402
import arch_common  # noqa: E402
from arch_rotation_corr import resample  # noqa: E402
from tangling_compare import rangenorm  # noqa: E402
from new_sims_metrics import proprio  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTD = HERE.parent / "images" / "final_figures" / "followup_trajectories"
OUTD.mkdir(parents=True, exist_ok=True)
KS = (3, 6, 10)
N_NULL = 200
M1C, GRUC, MLPC, KINC = "#b2182b", "#1f77b4", "#e6730f", "#555555"
LSTMC, RNNC, PROC = "#238b45", "#7b5ea7", "#17becf"
rng = np.random.default_rng(0)


def pcs(A, k):
    X = A - A.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:k].T
    if Z.shape[1] < k:                                   # fewer dims than k: pad with zeros
        Z = np.hstack([Z, np.zeros((Z.shape[0], k - Z.shape[1]))])
    return Z / np.linalg.norm(Z), s ** 2 / np.sum(s ** 2)


def psim(A, B):
    return float(np.sum(np.linalg.svd(A.T @ B, compute_uv=False)))


def align(B, A):
    return B @ orthogonal_procrustes(B, A)[0]


def phase_rand(A):
    """same amplitude spectrum per column, random phases; re-normalised."""
    F = np.fft.rfft(A - A.mean(0), axis=0)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, F.shape)); ph[0] = 1
    Z = np.fft.irfft(np.abs(F) * ph, n=A.shape[0], axis=0)
    return Z / np.linalg.norm(Z)


# ---------------------------------------------------------------------------------------------- data
keep, _ = P.screened()
mice = sorted({p.name for p in P.NEW.iterdir() if p.is_dir()} - P.DROP, key=int)
arch_common.SIM_DIR = P.NEW
bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
scaler = pickle.load(open(P.CK / "scaler.pkl", "rb"))

# 14 network-input columns: shoulder angles 0-2, elbow angle 3, shoulder speeds 4-6, elbow speed 7,
# hand position 8-10, elbow position 11-13
KGROUPS = {"Joint angles": [0, 1, 2, 3], "Joint speeds": [4, 5, 6, 7], "Hand position": [8, 9, 10],
           "Elbow position": [11, 12, 13], "Kinematics (all 14)": list(range(14))}
RAW = {}                                                  # (system, mouse) -> reach-averaged (50, n) array
for m in mice:
    Cs = P.m1_counts(m, sets[m]); ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
    RAW[("M1", m)] = np.mean([P.fast_resample(gaussian_filter1d(C[:, ku] / P.BIN, P.SIG_BINS, axis=0)) for C in Cs], 0)
    k14 = rangenorm(np.mean([resample(bm[m][g][0]) for g in sets[m]], 0)[:, P.KEEP_COLS])
    for n, c in KGROUPS.items():
        RAW[(n, m)] = k14[:, c]
    pr = [proprio(m, g) for g in sets[m]]
    fl_fv = np.mean([resample(p[0]) for p in pr], 0); nmus = fl_fv.shape[1] // 2
    RAW[("Fiber length", m)] = rangenorm(fl_fv[:, :nmus])
    RAW[("Fiber velocity", m)] = rangenorm(fl_fv[:, nmus:])
    RAW[("Tendon force", m)] = rangenorm(np.mean([resample(p[1]) for p in pr], 0))
    RAW[("Proprio (FL+FV)", m)] = np.hstack([RAW[("Fiber length", m)], RAW[("Fiber velocity", m)]])
    RAW[("Muscle activation", m)] = rangenorm(np.mean([resample(bm[m][g][1]) for g in sets[m]], 0))
    RAW[("Kin + proprio", m)] = np.hstack([RAW[("Kinematics (all 14)", m)], RAW[("Proprio (FL+FV)", m)]])
DATA_SYS = list(KGROUPS) + ["Fiber length", "Fiber velocity", "Proprio (FL+FV)", "Tendon force",
                            "Muscle activation", "Kin + proprio"]
X = {m: np.stack([scaler.transform(bm[m][g][0][:, P.KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}
NETS = [("rnn", True, "GRU trained"), ("lstm", True, "LSTM trained"), ("pure_rnn", True, "Vanilla RNN trained"),
        ("mlp", True, "MLP trained"), ("rnn", False, "GRU untrained"),
        ("mlp", False, "MLP untrained")]
NETRAW = {}
for tag, tr, lab in NETS:
    for m in mice:
        NETRAW[(lab, m)] = []
    for s in P.SEEDS:
        net = P.build(tag, D, s, tr, len(P.KEEP_COLS))
        for m in mice:
            H, _ = P.run_net(net, tag, D, X[m])
            NETRAW[(lab, m)].append(rangenorm(np.mean([resample(h) for h in H], 0)))
    print("  ran", lab, flush=True)
NETNAMES = [lab for _, _, lab in NETS]
dims = {n: RAW[(n, mice[0])].shape[1] for n in DATA_SYS}

# ---------------------------------------------------------------------------------------------- similarity
res = {"mice": mice, "dims": dims, "n_reach": {m: len(sets[m]) for m in mice}}
log = []
pr_ = lambda *a: (print(*a, flush=True), log.append(" ".join(str(x) for x in a)))
pr_(f"Delay {D} ms, {len(mice)} mice, {sum(len(v) for v in sets.values())} reaches. Data dims: {dims}")
for K in KS:
    M1E = {m: pcs(RAW[("M1", m)], K)[0] for m in mice}
    sim = {}
    for n in NETNAMES:
        sim[n] = np.array([np.mean([psim(M1E[m], pcs(B, K)[0]) for B in NETRAW[(n, m)]]) for m in mice])
    for n in DATA_SYS:
        sim[n] = np.array([psim(M1E[m], pcs(RAW[(n, m)], K)[0]) for m in mice])
    sim["Other mice's M1"] = np.array([np.mean([psim(M1E[m], M1E[o]) for o in mice if o != m]) for m in mice])
    sim["Phase-randomised M1"] = np.array([np.mean([psim(M1E[m], phase_rand(M1E[m])) for _ in range(N_NULL)])
                                           for m in mice])
    res[f"sim_K{K}"] = sim
    pr_(f"\n=== K = {K}: Procrustes similarity to the same mouse's M1, median [min-max] over mice "
        f"(* = system has fewer than K dims, zero-padded, so similarity is capped)")
    for n, v in sorted(sim.items(), key=lambda kv: -np.median(kv[1])):
        star = "*" if n in dims and dims[n] < K else " "
        pr_(f"  {n:22s}{star} {np.median(v):.3f} [{v.min():.3f}-{v.max():.3f}]")
    for a, b in [("GRU trained", "MLP trained"), ("LSTM trained", "MLP trained"), ("Vanilla RNN trained", "MLP trained"),
                 ("GRU trained", "LSTM trained"), ("GRU trained", "Vanilla RNN trained"), ("LSTM trained", "Vanilla RNN trained"),
                 ("LSTM trained", "Kinematics (all 14)"), ("Vanilla RNN trained", "Kinematics (all 14)"),
                 ("GRU trained", "Kinematics (all 14)"),
                 ("MLP trained", "Kinematics (all 14)"), ("Kinematics (all 14)", "Muscle activation"),
                 ("Kinematics (all 14)", "Proprio (FL+FV)"), ("GRU trained", "Phase-randomised M1"),
                 ("Kinematics (all 14)", "Phase-randomised M1"), ("Muscle activation", "Phase-randomised M1")]:
        w = wilcoxon(sim[a], sim[b])
        pr_(f"  {a} > {b}: {int(np.sum(sim[a] > sim[b]))}/{len(mice)} mice, p {w.pvalue:.4f}")

# ---------------------------------------------------------------------------------------------- per-PC capture
KP = 10
varexp = np.array([pcs(RAW[("M1", m)], KP)[1][:KP] for m in mice])
PER_PC_SYS = ["GRU trained", "LSTM trained", "Vanilla RNN trained", "MLP trained", "GRU untrained", "Kinematics (all 14)", "Proprio (FL+FV)",
              "Muscle activation", "Phase-randomised M1"]


def per_pc(n, m, K):
    A = pcs(RAW[("M1", m)], K)[0]
    if n in NETNAMES:
        Bs = [align(pcs(B, K)[0], A) for B in NETRAW[(n, m)]]
    elif n == "Phase-randomised M1":
        Bs = [align(phase_rand(A), A) for _ in range(N_NULL)]
    else:
        Bs = [align(pcs(RAW[(n, m)], K)[0], A)]
    return np.mean([[np.corrcoef(A[:, k], B[:, k])[0, 1] for k in range(K)] for B in Bs], 0)


cap = {K: {n: np.array([per_pc(n, m, K) for m in mice]) for n in PER_PC_SYS} for K in (6, KP)}
res["per_pc"] = cap; res["m1_varexp"] = varexp
pr_(f"\n=== Per-PC capture: correlation over time of M1 PC k with the aligned system's PC k (median over mice)")
pr_("  M1 variance explained: " + " ".join(f"PC{k + 1} {np.median(varexp[:, k]) * 100:.1f}%" for k in range(KP)))
for K in (6, KP):
    pr_(f"  aligned with K = {K}:")
    for n in PER_PC_SYS:
        pr_(f"    {n:22s} " + " ".join(f"{np.median(cap[K][n][:, k]):+.2f}" for k in range(K)))
pickle.dump(res, open(HERE / f"trajectory_followup_{D}.pkl", "wb"))
open(HERE / f"trajectory_followup_{D}.log", "w").write("\n".join(log))

# ---------------------------------------------------------------------------------------------- figure A/B: PC traces
tt = np.linspace(0, 1000 / 3, 50)


def trace_fig(K, ks, fname, title):
    fig, axes = plt.subplots(len(ks), len(mice), figsize=(1.6 * len(mice), 1.55 * len(ks) + 1.4), sharex=True)
    for j, m in enumerate(mice):
        A = pcs(RAW[("M1", m)], K)[0]
        ve = pcs(RAW[("M1", m)], K)[1]
        sy = [("GRU trained", GRUC, "-", 1.1), ("LSTM trained", LSTMC, "-", 1.0),
              ("Vanilla RNN trained", RNNC, "-", 1.0), ("MLP trained", MLPC, "-", 1.0)]
        lines = {n: np.mean([align(pcs(B, K)[0], A) for B in NETRAW[(n, m)]], 0) for n, *_ in sy}
        kn = align(pcs(RAW[("Kinematics (all 14)", m)], K)[0], A)
        for i, k in enumerate(ks):
            ax = axes[i, j]
            ax.plot(tt, A[:, k], color=M1C, lw=1.8, label="M1")
            for n, c, ls, lw in sy:
                ax.plot(tt, lines[n][:, k], color=c, ls=ls, lw=lw, label=n + " (mean of 20 seeds)")
            ax.plot(tt, kn[:, k], color=KINC, lw=.9, ls=":", label="Kinematics (14 inputs)")
            ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(False)
            ax.text(.02, .97, f"{ve[k] * 100:.0f}%", transform=ax.transAxes, fontsize=6, va="top", color=M1C)
            if i == 0:
                g = res[f"sim_K{K}"]
                ax.set_title(f"M{m} (n={len(sets[m])})\nGRU {g['GRU trained'][j]:.2f} LSTM {g['LSTM trained'][j]:.2f}\n"
                             f"RNN {g['Vanilla RNN trained'][j]:.2f} MLP {g['MLP trained'][j]:.2f}", fontsize=6)
            if j == 0:
                ax.set_ylabel(f"M1 PC{k + 1}", fontsize=8)
            if i == len(ks) - 1:
                ax.set_xlabel("ms from onset", fontsize=6.5); ax.tick_params(labelsize=6)
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1 - .5 / fig.get_figheight()), ncol=6)
    fig.suptitle(title, fontsize=8.5, y=.995)
    plt.tight_layout(rect=(0, 0, 1, 1 - .85 / fig.get_figheight()))
    fig.savefig(OUTD / fname, dpi=200); plt.close(fig)


trace_fig(6, [0, 1, 2], "A_pc1-3_nets.png",
          "M1 PCs 1-3 vs trained GRU, LSTM, vanilla RNN and MLP (delay 50) and kinematics; top-6 PCs of each system rotated onto "
          "M1 (Procrustes). Red % = M1 variance explained by that PC. Header = 6-PC similarity to M1")
trace_fig(6, [3, 4, 5], "B_pc4-6_nets.png",
          "M1 PCs 4-6 (same alignment as PCs 1-3: top-6 PCs rotated onto M1). Red % = M1 variance explained")

# ---------------------------------------------------------------------------------------------- figure C: per-PC capture
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
cols = {"GRU trained": GRUC, "LSTM trained": LSTMC, "Vanilla RNN trained": RNNC, "MLP trained": MLPC, "GRU untrained": "#9ecae1", "Kinematics (all 14)": KINC,
        "Proprio (FL+FV)": PROC, "Muscle activation": "#8c510a", "Phase-randomised M1": "#bbbbbb"}
for ax, K in zip(axes, (6, KP)):
    for n in PER_PC_SYS:
        v = cap[K][n]
        ax.errorbar(np.arange(1, K + 1), np.median(v, 0), yerr=[np.median(v, 0) - np.percentile(v, 25, 0),
                    np.percentile(v, 75, 0) - np.median(v, 0)], color=cols[n], marker="o", ms=3, lw=1.2,
                    capsize=2, label=n, ls="--" if "Phase" in n else "-")
    ax2 = ax.twinx(); ax2.bar(np.arange(1, K + 1), np.median(varexp[:, :K], 0) * 100, color=M1C, alpha=.12, width=.6)
    ax2.set_ylabel("M1 variance explained (%)", fontsize=8, color=M1C); ax2.tick_params(labelsize=7)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel("M1 PC"); ax.set_ylabel("corr(M1 PC, aligned system PC)"); ax.set_ylim(-.2, 1.02)
    ax.set_xticks(range(1, K + 1)); ax.set_title(f"Aligned on top {K} PCs (median, IQR over 13 mice)", fontsize=9)
    ax.axhline(0, color="k", lw=.5)
axes[0].legend(fontsize=7, frameon=False, loc="lower left")
plt.tight_layout(); fig.savefig(OUTD / "C_per_pc_capture.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------------------------- figure D: input groups
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
for ax, K in zip(axes, (3, 6)):
    sim = res[f"sim_K{K}"]
    names = [n for n in DATA_SYS + ["GRU trained", "LSTM trained", "Vanilla RNN trained", "MLP trained", "GRU untrained", "MLP untrained", "Other mice's M1", "Phase-randomised M1"]
             if not (K == 6 and n in dims and dims[n] < K)]
    names = sorted(names, key=lambda n: np.median(sim[n]))
    for i, n in enumerate(names):
        c = (GRUC if n.startswith("GRU") else MLPC if n.startswith("MLP") else LSTMC if n.startswith("LSTM")
             else RNNC if n.startswith("Vanilla") else M1C if "M1" in n
             else PROC if n in ("Fiber length", "Fiber velocity", "Proprio (FL+FV)", "Tendon force")
             else "#8c510a" if n == "Muscle activation" else KINC)
        v = sim[n]
        ax.scatter(v, np.full(len(v), i) + rng.uniform(-.15, .15, len(v)), s=8, color=c, alpha=.5)
        ax.plot([np.median(v)] * 2, [i - .3, i + .3], color=c, lw=2.2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} ({dims[n]})" if n in dims else n for n in names], fontsize=7.5)
    ax.set_xlabel(f"Procrustes similarity to same mouse's M1 (top {K} PCs)")
    ax.set_title(f"K = {K}" + (" (all groups)" if K == 3 else " (groups with >= 6 dims)"), fontsize=9)
    ax.grid(axis="x", alpha=.3)
fig.suptitle("Which signals resemble M1's population trajectory? Dots = mice, bar = median; (n) = number of signals in "
             "the group. References: other mice's M1 (ceiling), phase-randomised M1 (chance)", fontsize=8.5)
plt.tight_layout(); fig.savefig(OUTD / "D_input_groups.png", dpi=200); plt.close(fig)
print("wrote", OUTD)
