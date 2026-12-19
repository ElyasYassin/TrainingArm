"""
explore_trajectories_figure.py
==============================
Show the reach-averaged population trajectories behind the geometry result
(explore_geometry*.py). Per mouse: every system's top-6-PC trajectory (unit norm),
rotated onto that mouse's M1 by orthogonal Procrustes, plotted in M1's PC1/PC2 plane
(and PC1-3 over time). Delay 50, 5 seeds (thin lines), same embedding as the analysis.

Output: figures_mouse_ephys/new_correlation/9_explore/
          K_trajectories_examples.png  (4 mice x 7 systems, PC1 vs PC2)
          K_trajectories_all_mice.png  (13 mice, M1 vs trained GRU vs untrained GRU, PC1-3 over time)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import orthogonal_procrustes

sys.argv = sys.argv[:1] + ["--reviewed"]
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import torch                                                            # noqa: E402
import matplotlib                                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import new_sims_nets as NN                                              # noqa: E402
from new_sims_metrics import screened, NEW, DROP, BIN, SIG_BINS, m1_counts, fast_resample  # noqa: E402
from arch_rotation_corr import resample                                 # noqa: E402
from tangling_compare import CLS, rangenorm                             # noqa: E402
from arch_common import DEVICE                                          # noqa: E402
from explore_geometry import embed, psim                                # noqa: E402

SEEDS = NN.SEEDS[:5]
OUTD = HERE / "figures_mouse_ephys" / "new_correlation" / "9_explore"
NETS = [("rnn", "trained", "GRU+MLP trained", "#2b8cbe"), ("rnn", "untrained", "GRU+MLP untrained", "#9ecae1"),
        ("lstm", "trained", "LSTM trained", "#2ca25f"), ("mlp", "trained", "MLP trained", "#d95f0e")]


def align(B, A):
    R, _ = orthogonal_procrustes(B, A)
    return B @ R


def main():
    keep, _ = screened()
    mice = sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)
    cache = pickle.load(open(HERE / "new_sims_cache.pkl", "rb"))
    bn = NN.load(NEW, mice)
    sets = {m: sorted(g for g in bn[m] if g in keep) for m in mice}
    S = {}
    for m in mice:
        Cs = m1_counts(m, sets[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        S[("M1", m)] = [embed(np.mean([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku]
                                       for C in Cs], 0))]
        S[("shuffled M1", m)] = [embed(A) for A in cache["shuf"][f"auto|{m}"][:5]]
        S[("kinematics", m)] = [embed(rangenorm(np.mean([resample(bn[m][g][2]) for g in sets[m]], 0)))]
        S[("muscles", m)] = [embed(rangenorm(np.mean([resample(bn[m][g][1]) for g in sets[m]], 0)))]
    scaler = pickle.load(open(NN.CKDIR / "scaler.pkl", "rb"))
    X, _ = NN.prep(bn, sets, scaler)
    c = "fb50only"
    for t, st, lab, _ in NETS:
        for m in mice:
            S[(lab, m)] = []
        for sd in SEEDS:
            torch.manual_seed(sd)
            U0, _ = NN.inputs_for(c, next(iter(X.values()))[:1])
            net = CLS[t](U0.shape[-1], 21).to(DEVICE)
            if st == "trained":
                net.load_state_dict(torch.load(NN.CKDIR / f"{NN.CONDS[c]}_{t}_seed{sd}.pt",
                                               map_location=DEVICE, weights_only=True))
            net.eval()
            for m in mice:
                H, _ = NN.run_net(net, t, c, X[m])
                S[(lab, m)].append(embed(rangenorm(np.mean([resample(h) for h in H], 0))))
        print("  ", lab, flush=True)

    cols = [("M1", "#b2182b")] + [(lab, col) for _, _, lab, col in NETS] + \
           [("kinematics", "#555"), ("muscles", "#8c510a"), ("shuffled M1", "#999")]
    sim = {(nm, m): float(np.mean([psim(S[("M1", m)][0], b) for b in S[(nm, m)]])) for nm, _ in cols for m in mice}
    tt = np.linspace(0, 1 / 3 * 1000, 50)

    # ---- Figure 1: 4 example mice (best / 2 middle / worst GRU similarity), PC1 vs PC2 in M1's frame
    order = sorted(mice, key=lambda m: -sim[("GRU+MLP trained", m)])
    ex = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
    fig, axes = plt.subplots(len(ex), len(cols), figsize=(2.1 * len(cols), 2.15 * len(ex)))
    for i, m in enumerate(ex):
        A = S[("M1", m)][0]
        for j, (nm, col) in enumerate(cols):
            ax = axes[i, j]
            ax.plot(A[:, 0], A[:, 1], color="#b2182b", lw=1, ls="--", alpha=.45 if nm != "M1" else 1)
            for B in S[(nm, m)]:
                Z = align(B, A) if nm != "M1" else B
                ax.plot(Z[:, 0], Z[:, 1], color=col, lw=1.6 if len(S[(nm, m)]) == 1 else 1, alpha=.9)
                ax.plot(Z[0, 0], Z[0, 1], "o", color=col, ms=3)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect("equal", "datalim")
            for s in ax.spines.values():
                s.set_color("#ccc")
            ax.set_title(("M1" if nm == "M1" else f"{nm}\nsim {sim[(nm, m)]:.2f}") if i == 0 else
                         ("" if nm == "M1" else f"sim {sim[(nm, m)]:.2f}"), fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"M{m}  (n={len(sets[m])})", fontsize=8.5)
    fig.suptitle("Reach-averaged population trajectories (delay 50), each rotated onto the same mouse's M1 "
                 "(Procrustes, top-6 PCs) and shown in M1's PC1–PC2 plane.\nRed dashed = M1; dot = movement "
                 "onset; thin lines = 5 seeds; sim = Procrustes similarity to M1 (1 = identical shape). "
                 "Rows: best → worst mouse for trained GRU.", fontsize=9, y=.995)
    plt.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(OUTD / "K_trajectories_examples.png", dpi=140); plt.close(fig)

    # ---- Figure 2: all 13 mice, PC1-3 over time: M1 vs trained / untrained GRU (aligned, seed-mean)
    fig, axes = plt.subplots(3, len(mice), figsize=(1.75 * len(mice), 5.2), sharex=True)
    for j, m in enumerate(mice):
        A = S[("M1", m)][0]
        tr = np.mean([align(B, A) for B in S[("GRU+MLP trained", m)]], 0)
        un = np.mean([align(B, A) for B in S[("GRU+MLP untrained", m)]], 0)
        kn = align(S[("kinematics", m)][0], A)
        for k in range(3):
            ax = axes[k, j]
            ax.plot(tt, A[:, k], color="#b2182b", lw=1.8, label="M1")
            ax.plot(tt, tr[:, k], color="#2b8cbe", lw=1.3, label="GRU+MLP trained")
            ax.plot(tt, un[:, k], color="#9ecae1", lw=1.1, ls="--", label="GRU+MLP untrained")
            ax.plot(tt, kn[:, k], color="#555", lw=.9, ls=":", label="kinematics")
            ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(False)
            if k == 0:
                ax.set_title(f"M{m} (n={len(sets[m])})\nGRU {sim[('GRU+MLP trained', m)]:.2f} / "
                             f"unt {sim[('GRU+MLP untrained', m)]:.2f}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"M1 PC{k + 1}", fontsize=8)
            if k == 2:
                ax.set_xlabel("ms from onset", fontsize=7); ax.tick_params(labelsize=6)
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, .955), ncol=4)
    fig.suptitle("All 13 mice: M1's top-3 PCs over the reach vs trained / untrained GRU+MLP (delay 50, mean of 5 "
                 "seeds) and kinematics, each Procrustes-rotated onto M1", fontsize=9.5, y=.995)
    plt.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(OUTD / "K_trajectories_all_mice.png", dpi=140); plt.close(fig)
    print("examples:", ex)


if __name__ == "__main__":
    main()
