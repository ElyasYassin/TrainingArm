"""
best_worst_seeds.py
===================
Within one architecture (GRU+MLP) and each condition (kin-driven, delay 50,
cue only): the 2 best and 2 worst of the 20 seeds, ranked by tangling
closeness to M1 (median over mice of |log T_net - log T_M1|;
seed_distribution.load_scores). Reach-averaged trajectories per mouse overlaid
on M1, as in best_worst_models.py. Panel title: Procrustes shape similarity to
M1 (1 - disparity, as in trajectory_shape_match.py) for each seed.

Output: figures_mouse_ephys/best_worst_seeds.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python best_worst_seeds.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import procrustes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from shared_rotation_figure import zscored, analyse                    # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, CONDS, inputs_for                    # noqa: E402
from cv_oof import hidden                                              # noqa: E402
from seed_distribution import load_scores, SEEDS                       # noqa: E402

TAG = "rnn"
COND_SHOW = [("kin", "kin-driven"), ("fb50only", "delay 50"), ("cue", "cue only")]
PREFIX = {c: p for c, p, _ in CONDS}
RANKS = [("best", 0, "#1f77b4"), ("2nd best", 1, "#17becf"), ("2nd worst", -2, "#ff7f0e"), ("worst", -1, "#d62728")]
FIG = HERE / "figures_mouse_ephys"


def sim(a, b):
    return 1.0 - procrustes(a, b)[2]


def main():
    S = load_scores()
    pick = {}
    for cond, lab in COND_SHOW:
        c = np.array(S[f"{cond}|trained|{TAG}"]["closeness"])
        o = np.argsort(-c)
        pick[cond] = [(rl, SEEDS[o[i]], float(np.exp(-c[o[i]])), col) for rl, i, col in RANKS]
        print(f"{lab:11s} GRU+MLP  " + "  ".join(f"{rl} s{s} (x{f:.2f})" for rl, s, f, _ in pick[cond]))

    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    mice = sorted(json.load(open(HERE / "reach_all_metrics.json"))["points"], key=int)
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
    rng = np.random.default_rng(0)
    m1 = {m: analyse(np.stack([zscored(al[m][g]["m1_new"]) for g in gids[m]]), rng)[0] for m in mice}
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    traj = {}
    for cond, _ in COND_SHOW:
        for _, s, _, _ in pick[cond]:
            torch.manual_seed(s)
            U0, _ = inputs_for(cond, Xm[mice[0]][:1])
            n = CLS[TAG](U0.shape[-1], Mo).to(DEVICE)
            n.load_state_dict(torch.load(HERE / f"{PREFIX[cond]}_{TAG}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            n.eval()
            for m in mice:
                U, off = inputs_for(cond, Xm[m])
                with torch.no_grad():
                    H = hidden(n, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
                traj[(cond, s, m)] = analyse(np.stack([zscored(resample(h)) for h in H]), rng)[0]

    fig, axes = plt.subplots(len(mice), len(COND_SHOW), figsize=(4.2 * len(COND_SHOW), 3.4 * len(mice)))
    print("\nProcrustes similarity to M1 (mean over mice):")
    for j, (cond, lab) in enumerate(COND_SHOW):
        for rl, s, f, _ in pick[cond]:
            print(f"  {lab:11s} {rl:10s} s{s:<5} {np.mean([sim(m1[m], traj[(cond, s, m)]) for m in mice]):.2f}")
        for i, m in enumerate(mice):
            ax = axes[i, j]
            P = m1[m] / (np.linalg.norm(m1[m], axis=1).max() + 1e-12)
            ax.plot(P[:, 0], P[:, 1], "-", color="k", lw=2.6, zorder=6, label="M1")
            ax.plot(P[0, 0], P[0, 1], "o", color="k", ms=5, zorder=7)
            sims = []
            for rl, s, f, col in pick[cond]:
                Q = traj[(cond, s, m)]
                sims.append(sim(m1[m], Q))
                Q = Q / (np.linalg.norm(Q, axis=1).max() + 1e-12)
                ax.plot(Q[:, 0], Q[:, 1], "-", color=col, lw=1.7, label=f"{rl}: seed {s} (x{f:.2f})")
                ax.plot(Q[0, 0], Q[0, 1], "o", color=col, ms=4)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#ccc")
            ax.set_title(("" if i else f"{lab} GRU+MLP\n") + f"M{m} · shape sim. "
                         + " / ".join(f"{x:.2f}" for x in sims), fontsize=8.5)
            if i == 0:
                ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(.5, 1.22), frameon=False)
    fig.suptitle("2 best and 2 worst of 20 seeds (GRU+MLP), ranked by how close their tangling is to M1 "
                 "(x = fold distance)\nblack = M1 · blue = best · teal = 2nd best · orange = 2nd worst · "
                 "red = worst · dot = reach start\nreach-averaged trajectories, each in its own top-2 PC plane; "
                 "shape sim. = 1 - Procrustes disparity vs M1, in legend order", fontsize=10.5, y=1.02)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"best_worst_seeds.{ext}", dpi=120, bbox_inches="tight")
    print("saved figures_mouse_ephys/best_worst_seeds.png/.svg")


if __name__ == "__main__":
    main()
