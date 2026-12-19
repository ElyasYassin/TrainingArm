"""
input_groups_figure.py -- which signals resemble M1? trajectory similarity AND tangling, per input group and network
(2026-12-10, Mazen's question on which kinematic aspects / muscles are informative; tangling version requested).

Delay 50 ms, 13 mice, v2-screen reaches, reach-averaged (onset -> +333 ms, 50 points).
Networks (20 seeds, mean per mouse): MLP, RNN (pure_rnn), GRU (gru_linear), LSTM (lstm_cifg_noo); trained and untrained.
Left : Procrustes similarity to the same mouse's M1, top 3 PCs (every group has >= 3 signals), unit norm,
       orthogonal Procrustes, similarity = sum of singular values of A'B (1 = identical).
Right: tangling (Russo Q, median over time, top 6 PCs, as in the paper) divided by the same mouse's M1 tangling,
       log scale; 1 = M1 level. Groups with fewer than 6 signals use all they have (*).
References: other mice's M1, phase-randomised M1 (same spectrum per PC, random phases).
Run: cd scripts/mouse_data && python input_groups_figure.py
 -> ../images/final_figures/mazen_figures/fig_input_groups.png, input_groups_figure.{log,pkl}
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
D = 50
sys.argv = [sys.argv[0], f"--delays={D}"]
import torch  # noqa: E402
import paper13_analysis as P  # noqa: E402
import arch_common  # noqa: E402
from arch_rotation_corr import resample  # noqa: E402
from tangling_compare import rangenorm  # noqa: E402
from new_sims_metrics import proprio  # noqa: E402
from mech_variants import VARIANTS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTD = HERE.parent / "images" / "final_figures" / "mazen_figures"; OUTD.mkdir(parents=True, exist_ok=True)
CKM = HERE / "newsims_ckpt_mech"
K_SIM = 3
N_NULL = 200
rng = np.random.default_rng(0)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def pcs(A, k):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:k].T
    if Z.shape[1] < k:
        Z = np.hstack([Z, np.zeros((Z.shape[0], k - Z.shape[1]))])
    return Z / np.linalg.norm(Z)


psim = lambda A, B: float(np.sum(np.linalg.svd(A.T @ B, compute_uv=False)))


def phase_rand(A):
    F = np.fft.rfft(A - A.mean(0), axis=0)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, F.shape)); ph[0] = 1
    Z = np.fft.irfft(np.abs(F) * ph, n=A.shape[0], axis=0)
    return Z / np.linalg.norm(Z)


# ------------------------------------------------------------------------------------------------ data
keep, _ = P.screened()
mice = sorted({p.name for p in P.NEW.iterdir() if p.is_dir()} - P.DROP, key=int)
arch_common.SIM_DIR = P.NEW
bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
scaler = pickle.load(open(P.CK / "scaler.pkl", "rb"))
# network inputs: shoulder angles 0-2, elbow angle 3, shoulder speeds 4-6, elbow speed 7, hand pos 8-10, elbow pos 11-13
KGROUPS = {"Joint angles": [0, 1, 2, 3], "Joint speeds": [4, 5, 6, 7], "Hand position": [8, 9, 10],
           "Elbow position": [11, 12, 13], "All kinematics": list(range(14))}
RAW = {}
for m in mice:
    Cs = P.m1_counts(m, sets[m]); ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
    RAW[("M1", m)] = np.mean([P.fast_resample(gaussian_filter1d(C[:, ku] / P.BIN, P.SIG_BINS, axis=0)) for C in Cs], 0)
    k14 = rangenorm(np.mean([resample(bm[m][g][0]) for g in sets[m]], 0)[:, P.KEEP_COLS])
    for n_, c in KGROUPS.items():
        RAW[(n_, m)] = k14[:, c]
    pr = [proprio(m, g) for g in sets[m]]
    fl_fv = np.mean([resample(p[0]) for p in pr], 0); nm = fl_fv.shape[1] // 2
    RAW[("Fiber length", m)] = rangenorm(fl_fv[:, :nm])
    RAW[("Fiber velocity", m)] = rangenorm(fl_fv[:, nm:])
    RAW[("Tendon force", m)] = rangenorm(np.mean([resample(p[1]) for p in pr], 0))
    RAW[("Muscle activation", m)] = rangenorm(np.mean([resample(bm[m][g][1]) for g in sets[m]], 0))
DATA = list(KGROUPS) + ["Fiber length", "Fiber velocity", "Tendon force", "Muscle activation"]
dims = {n_: RAW[(n_, mice[0])].shape[1] for n_ in DATA}
X = {m: np.stack([scaler.transform(bm[m][g][0][:, P.KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}

NETS = [("mlp", "MLP", "#e6730f", "#f5b97f"), ("pure_rnn", "RNN", "#7b5ea7", "#c5b6dc"),
        ("gru_linear", "GRU", "#1f77b4", "#9ecae1"), ("lstm_cifg_noo", "LSTM", "#0b7a5e", "#8fd1bd")]


def build(tag, s, tr):
    if tag not in VARIANTS:
        return P.build(tag, D, s, tr, len(P.KEEP_COLS))
    torch.manual_seed(s)
    net = VARIANTS[tag](len(P.KEEP_COLS), 21).to(P.DEVICE)
    if tr:
        net.load_state_dict(torch.load(CKM / f"arch_fb{D}only_{tag}_seed{s}.pt", map_location=P.DEVICE, weights_only=True))
    return net.eval()


NETRAW = {}
for tag, lab, _, _ in NETS:
    for tr in (True, False):
        name = f"{lab}" + ("" if tr else " untrained")
        for m in mice:
            NETRAW[(name, m)] = []
        for s in P.SEEDS:
            net = build(tag, s, tr)
            for m in mice:
                H, _ = P.run_net(net, tag, D, X[m])
                NETRAW[(name, m)].append(rangenorm(np.mean([resample(h) for h in H], 0)))
        say("  ran", name)
NETNAMES = [f"{lab}{sfx}" for _, lab, _, _ in NETS for sfx in ("", " untrained")]

# ------------------------------------------------------------------------------------------------ metrics
SIM, TAN = {}, {}
m1t = np.array([P.tang(RAW[("M1", m)], True) for m in mice])
M1E = {m: pcs(RAW[("M1", m)], K_SIM) for m in mice}
for n_ in NETNAMES:
    SIM[n_] = np.array([np.mean([psim(M1E[m], pcs(B, K_SIM)) for B in NETRAW[(n_, m)]]) for m in mice])
    TAN[n_] = np.array([np.mean([P.tang(B) for B in NETRAW[(n_, m)]]) for m in mice]) / m1t
for n_ in DATA:
    SIM[n_] = np.array([psim(M1E[m], pcs(RAW[(n_, m)], K_SIM)) for m in mice])
    TAN[n_] = np.array([P.tang(RAW[(n_, m)]) for m in mice]) / m1t
SIM["Other mice's M1"] = np.array([np.mean([psim(M1E[m], M1E[o]) for o in mice if o != m]) for m in mice])
TAN["Other mice's M1"] = np.array([np.mean([m1t[j] for j in range(len(mice)) if j != i]) for i in range(len(mice))]) / m1t
SIM["Phase-randomised M1"] = np.array([np.mean([psim(M1E[m], phase_rand(M1E[m])) for _ in range(N_NULL)]) for m in mice])
TAN["Phase-randomised M1"] = np.array([np.mean([P.tang(phase_rand(pcs(RAW[("M1", m)], 6)), True) for _ in range(N_NULL)])
                                       for m in mice]) / m1t
assert abs(np.median(m1t) - np.median([P.tang(RAW[("M1", m)], True) for m in mice])) < 1e-12

say(f"Delay {D} ms, {len(mice)} mice. similarity: top {K_SIM} PCs; tangling: median Q, top 6 PCs, / same mouse's M1")
say(f"M1 tangling median {np.median(m1t):.4f}")
order = sorted(SIM, key=lambda n_: np.median(SIM[n_]))
for n_ in order[::-1]:
    say(f"  {n_:22s} sim {np.median(SIM[n_]):.3f} [{SIM[n_].min():.3f}-{SIM[n_].max():.3f}]   "
        f"tangling x M1 {np.median(TAN[n_]):6.2f} [{TAN[n_].min():.2f}-{TAN[n_].max():.2f}]")
say("\npaired tests over mice (Wilcoxon):")
for a, b in [("GRU", "MLP"), ("LSTM", "MLP"), ("RNN", "MLP"), ("GRU", "All kinematics"), ("LSTM", "All kinematics"),
             ("MLP", "All kinematics"), ("RNN", "All kinematics"), ("GRU", "GRU untrained"), ("LSTM", "LSTM untrained"),
             ("All kinematics", "Muscle activation")]:
    ws, wt = wilcoxon(SIM[a], SIM[b]), wilcoxon(TAN[a], TAN[b])
    say(f"  {a} vs {b}: sim higher {int(np.sum(SIM[a] > SIM[b]))}/13 p {ws.pvalue:.4f} | "
        f"tangling lower {int(np.sum(TAN[a] < TAN[b]))}/13 p {wt.pvalue:.4f}")
pickle.dump(dict(mice=mice, SIM=SIM, TAN=TAN, m1t=m1t, dims=dims), open(HERE / "input_groups_figure.pkl", "wb"))

# ------------------------------------------------------------------------------------------------ figure
COL = {}
for _, lab, c, cu in NETS:
    COL[lab], COL[f"{lab} untrained"] = c, cu
COL.update({"Other mice's M1": "#b2182b", "Phase-randomised M1": "#e8a3a3", "Muscle activation": "#8c510a",
            "Tendon force": "#8c510a", "Fiber length": "#17becf", "Fiber velocity": "#17becf"})
for n_ in KGROUPS:
    COL[n_] = "#555555"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(11, 6.4), sharey=True, gridspec_kw=dict(wspace=.08))
lab_ = lambda n_: f"{n_} ({dims[n_]})" + ("*" if dims[n_] < 6 else "") if n_ in dims else n_
for ax, V, xl in ((axes[0], SIM, f"similarity to same mouse's M1 (top {K_SIM} PCs)"),
                  (axes[1], TAN, "tangling relative to same mouse's M1")):
    for i, n_ in enumerate(order):
        v = V[n_]
        ax.scatter(v, np.full(len(v), i) + rng.uniform(-.15, .15, len(v)), s=8, color=COL[n_], alpha=.55)
        ax.plot([np.median(v)] * 2, [i - .32, i + .32], color=COL[n_], lw=2.4)
    ax.set_xlabel(xl); ax.grid(axis="x", alpha=.3)
axes[1].set_xscale("log")
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
axes[1].xaxis.set_major_locator(FixedLocator([.5, 1, 2, 5, 10, 20, 50]))
axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x")); axes[1].xaxis.set_minor_formatter(NullFormatter())
axes[1].axvline(1, color="#b2182b", lw=1.2, ls="--")
axes[1].text(1, len(order) - .3, " M1", color="#b2182b", fontsize=8, va="bottom")
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([lab_(n_) for n_ in order])
axes[0].set_title("A  Trajectory shape (higher = more M1-like)", loc="left", fontsize=9, fontweight="bold")
axes[1].set_title("B  Tangling (1 = M1 level)", loc="left", fontsize=9, fontweight="bold")
fig.text(.01, .005, f"{D} ms delay; dots = mice, bar = median; (n) = signals in group; * fewer than 6 signals. "
         "Networks: mean of 20 seeds.", fontsize=7, color="#444444")
fig.savefig(OUTD / "fig_input_groups.png", dpi=180, bbox_inches="tight"); plt.close(fig)
open(HERE / "input_groups_figure.log", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
say("wrote", OUTD / "fig_input_groups.png")
