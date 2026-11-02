"""
best_worst_models.py
====================
The 2 best and 2 worst trained models overall (all conditions x architectures x
20 seeds = 300 models), ranked by tangling closeness to M1 (median over mice of
|log T_net - log T_M1|; seed_distribution.load_scores). Reach-averaged
trajectories per mouse overlaid on M1, as in best_seed_trajectories.py.

Output: figures_mouse_ephys/best_worst_models.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python best_worst_models.py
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

CLAB = {"kin": "kin-driven", "fb25only": "delay 25", "fb50only": "delay 50", "cue": "cue only"}
ALAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "mlp": "MLP"}
PREFIX = {c: p for c, p, _ in CONDS}
STYLE = [("#1f77b4", "-"), ("#17becf", "-"), ("#d62728", "-"), ("#ff7f0e", "-")]
FIG = HERE / "figures_mouse_ephys"
# --cond fb50only restricts the ranking to one input condition
COND = sys.argv[sys.argv.index("--cond") + 1] if "--cond" in sys.argv else None
# --add pure_rnn also shows the best and worst seed of that architecture
ADD = [sys.argv[sys.argv.index("--add") + 1]] if "--add" in sys.argv else []
SUF = (f"_{COND}" if COND else "") + "".join(f"_{t}" for t in ADD)


def main():
    S = load_scores()
    allm = [(S[k]["closeness"][i], k.split("|")[0], k.split("|")[2], s)
            for k in S if "|trained|" in k and (COND is None or k.startswith(COND + "|"))
            for i, s in enumerate(SEEDS)]
    allm.sort(key=lambda x: -x[0])
    pick = [("best", *allm[0]), ("2nd best", *allm[1])]
    style = STYLE[:2]
    for tag in ADD:                      # best and worst seed of an extra architecture
        mine = [x for x in allm if x[2] == tag]
        pick += [(f"best {ALAB[tag]}", *mine[0]), (f"worst {ALAB[tag]}", *mine[-1])]
        style += [("#9467bd", "-"), ("#5b2a86", "-")]
    pick += [("2nd worst", *allm[-2]), ("worst", *allm[-1])]
    style += [STYLE[3], STYLE[2]]
    print(f"ranked {len(allm)} trained models by tangling closeness to M1")
    for lab, c, cond, tag, s in pick:
        rank = 1 + [x[1:] for x in allm].index((cond, tag, s))
        print(f"  {lab:18s} {CLAB[cond]:10s} {ALAB[tag]:12s} seed {s:<5} x{np.exp(-c):.2f} from M1"
              f"  rank {rank}/{len(allm)}")

    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    mice = sorted(json.load(open(HERE / "reach_all_metrics.json"))["points"], key=int)
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
    rng = np.random.default_rng(0)
    m1 = {m: analyse(np.stack([zscored(al[m][g]["m1_new"]) for g in gids[m]]), rng) for m in mice}
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    traj = {}
    for lab, _, cond, tag, s in pick:
        torch.manual_seed(s)
        U0, _ = inputs_for(cond, Xm[mice[0]][:1])
        n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
        n.load_state_dict(torch.load(HERE / f"{PREFIX[cond]}_{tag}_seed{s}.pt", map_location=DEVICE, weights_only=True))
        n.eval()
        for m in mice:
            U, off = inputs_for(cond, Xm[m])
            with torch.no_grad():
                H = hidden(n, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
            traj[(lab, m)] = analyse(np.stack([zscored(resample(h)) for h in H]), rng)

    fig, axes = plt.subplots(len(mice), len(pick), figsize=(3.25 * len(pick), 3.1 * len(mice)))
    for i, m in enumerate(mice):
        for j, ((lab, c, cond, tag, s), (col, ls)) in enumerate(zip(pick, style)):
            ax = axes[i, j]
            for P, st, cc, lw, lb in ((m1[m][0], "-", "k", 2.4, f"M1 (mouse {m})"),
                                      (traj[(lab, m)][0], ls, col, 2.0,
                                       f"{lab}: {CLAB[cond]} {ALAB[tag]} seed {s}")):
                P = P / (np.linalg.norm(P, axis=1).max() + 1e-12)
                ax.plot(P[:, 0], P[:, 1], st, color=cc, lw=lw, label=lb)
                ax.plot(P[0, 0], P[0, 1], "o", color=cc, ms=5)
            if i == 0:
                ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(.5, 1.18), frameon=False)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#ccc")
            head = f"{lab.upper()}: {CLAB[cond]} {ALAB[tag]} s{s} (x{np.exp(-c):.2f})\n" if i == 0 else ""
            ax.set_title(f"{head}M{m} · shape sim. {1 - procrustes(m1[m][0], traj[(lab, m)][0])[2]:.2f}"
                         f" · turns M1 {m1[m][1]:.2f} / net {traj[(lab, m)][1]:.2f}", fontsize=8)
    fig.suptitle(f"2 best and 2 worst of {len(allm)} trained {CLAB[COND] + ' ' if COND else ''}models, ranked by how close their tangling is to M1\n"
                 "black = M1 · blue = best · teal = 2nd best · orange = 2nd worst · red = worst"
                 + "".join(f" · light/dark purple = best/worst {ALAB[t]}" for t in ADD) + "\n"
                 "reach-averaged trajectories, each in its own top-2 PC plane (orientation arbitrary); "
                 "dot = reach start · shape sim. = 1 - Procrustes disparity vs M1", fontsize=11, y=1.02)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"best_worst_models{SUF}.{ext}", dpi=120, bbox_inches="tight")
    print("saved figures_mouse_ephys/best_worst_models.png/.svg")


if __name__ == "__main__":
    main()
