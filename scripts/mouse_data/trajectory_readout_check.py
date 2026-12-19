"""
trajectory_readout_check.py -- why do LSTM / vanilla RNN match M1 worse than the GRU?
Confound: GRU ('rnn') = GRU + 2-layer MLP head; LSTM, vanilla RNN, MLP and GRU+lin read muscles LINEARLY
from the analysed layer. Compares, same processing as trajectory_followup.py (K = 6, delay 50, 20 seeds):
GRU (MLP head), GRU+lin, LSTM h, LSTM cell state c, vanilla RNN, MLP; similarity to M1, to the muscle
trajectory and to the kinematics trajectory.
Run: cd scripts/mouse_data && python trajectory_readout_check.py -> trajectory_readout_check_50.log
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
D, K = 50, 6
sys.argv = [sys.argv[0], f"--delays={D}"]
import paper13_analysis as P  # noqa: E402
import arch_common  # noqa: E402
import arch_cue_train as ACT  # noqa: E402
from arch_rotation_corr import resample  # noqa: E402
from tangling_compare import rangenorm  # noqa: E402


def pcs(A):
    X = A - A.mean(0)
    Z = X @ np.linalg.svd(X, full_matrices=False)[2][:K].T
    return Z / np.linalg.norm(Z)


def psim(A, B):
    return float(np.sum(np.linalg.svd(A.T @ B, compute_uv=False)))


keep, _ = P.screened()
mice = sorted({p.name for p in P.NEW.iterdir() if p.is_dir()} - P.DROP, key=int)
arch_common.SIM_DIR = P.NEW
bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
scaler = pickle.load(open(P.CK / "scaler.pkl", "rb"))
REF = {}
for m in mice:
    Cs = P.m1_counts(m, sets[m]); ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
    REF[("M1", m)] = pcs(np.mean([P.fast_resample(gaussian_filter1d(C[:, ku] / P.BIN, P.SIG_BINS, axis=0)) for C in Cs], 0))
    REF[("Muscles", m)] = pcs(rangenorm(np.mean([resample(bm[m][g][1]) for g in sets[m]], 0)))
    REF[("Kinematics", m)] = pcs(rangenorm(np.mean([resample(bm[m][g][0]) for g in sets[m]], 0)[:, P.KEEP_COLS]))
X = {m: np.stack([scaler.transform(bm[m][g][0][:, P.KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}


def lstm_cell(net, Xm):
    """last-layer cell state c over time (nn.LSTM only returns c at the end, so step it)."""
    U = torch.from_numpy(np.ascontiguousarray(ACT.delayed_only_inputs(Xm, D))).to(arch_common.DEVICE)
    lstm = net.rnn; L = lstm.num_layers; Hs = lstm.hidden_size
    h = torch.zeros(L, U.shape[0], Hs, device=U.device); c = torch.zeros_like(h); out = []
    with torch.no_grad():
        for t in range(U.shape[1]):
            _, (h, c) = lstm(U[:, t:t + 1], (h, c)); out.append(c[-1].cpu().numpy())
    return np.stack(out, 1)[:, ACT.PREP:]


SYS = [("GRU (MLP head)", "rnn", "h"), ("GRU + linear readout", "gru_linear", "h"), ("LSTM h", "lstm", "h"),
       ("LSTM cell c", "lstm", "c"), ("Vanilla RNN", "pure_rnn", "h"), ("MLP", "mlp", "h")]
sim = {}
for lab, tag, kind in SYS:
    acc = {r: np.zeros(len(mice)) for r in ("M1", "Muscles", "Kinematics")}
    for s in P.SEEDS:
        net = P.build(tag, D, s, True, len(P.KEEP_COLS))
        for i, m in enumerate(mice):
            H = P.run_net(net, tag, D, X[m])[0] if kind == "h" else lstm_cell(net, X[m])
            B = pcs(rangenorm(np.mean([resample(h) for h in H], 0)))
            for r in acc:
                acc[r][i] += psim(REF[(r, m)], B) / len(P.SEEDS)
    sim[lab] = acc
    print("  ran", lab, flush=True)

log = [f"Delay {D}, K = {K}, 13 mice, 20 seeds. Procrustes similarity of each network layer (median over mice) to:",
       f"  {'':22s} {'M1':>6s} {'muscles':>8s} {'kinematics':>10s}"]
for lab, *_ in SYS:
    log.append(f"  {lab:22s} {np.median(sim[lab]['M1']):6.3f} {np.median(sim[lab]['Muscles']):8.3f} "
               f"{np.median(sim[lab]['Kinematics']):10.3f}")
log.append("\nPaired over mice, similarity to M1:")
for a, b in [("GRU (MLP head)", "GRU + linear readout"), ("GRU + linear readout", "LSTM h"), ("LSTM cell c", "LSTM h"),
             ("GRU + linear readout", "Vanilla RNN"), ("GRU + linear readout", "MLP"), ("LSTM h", "MLP"),
             ("LSTM cell c", "GRU (MLP head)"), ("Vanilla RNN", "MLP")]:
    x, y = sim[a]["M1"], sim[b]["M1"]
    log.append(f"  {a} > {b}: {int(np.sum(x > y))}/13, p {wilcoxon(x, y).pvalue:.4f}")
r = [np.corrcoef([sim[l]["Muscles"][i] for l, *_ in SYS], [sim[l]["M1"][i] for l, *_ in SYS])[0, 1] for i in range(len(mice))]
log.append(f"\nWithin mouse, across the 6 layers: corr(similarity to muscles, similarity to M1) median {np.median(r):+.2f}")
print("\n".join(log))
open(HERE / f"trajectory_readout_check_{D}.log", "w").write("\n".join(log))
pickle.dump(sim, open(HERE / f"trajectory_readout_check_{D}.pkl", "wb"))
