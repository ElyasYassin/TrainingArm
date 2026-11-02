"""
best_seed_trajectories.py
=========================
Best (and worst) seeds per condition, and their reach-averaged trajectories
overlaid on M1, in the style of shared_rotation_figure.py.

"Best" = tangling closeness to M1 (median over mice of |log T_net - log T_M1|,
reach-averaged Russo tangling), the one M1 measure that passes the spike
shuffle (scores from seed_distribution.load_scores). Also printed: best seeds
by held-out task fit (kin only, arch_seeds.json), by closeness of net turns
(shared_rotation_seeds.json), and by mean p (seed_mean_p.json).

Panels: rows = mice, columns = kin-driven / delay 50 / cue-only GRU+MLP.
Each panel: M1 (black), kinematics (grey dashed), best seed (colour), worst seed
(same colour, thin dotted), each in its own top-2 PC plane, scaled to unit size.

Output: figures_mouse_ephys/best_seed_trajectories.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python best_seed_trajectories.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from shared_rotation_figure import zscored, analyse                    # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, inputs_for                           # noqa: E402
from cv_oof import hidden                                              # noqa: E402
from seed_distribution import load_scores, SEEDS                       # noqa: E402

COLS = [("kin", "arch", "kin-driven", "#d62728"), ("fb50only", "arch_fb50only", "delay 50 ms", "#ff7f0e"),
        ("cue", "arch_cue", "cue only", "#1f77b4")]
TAG = "rnn"
FIG = HERE / "figures_mouse_ephys"


def main():
    S = load_scores()
    sel = {}
    print("Best / worst seeds by tangling closeness to M1 (GRU+MLP; 0 = identical, in log units)")
    for cond, _, lab, _ in COLS:
        c = np.array(S[f"{cond}|trained|{TAG}"]["closeness"])
        o = np.argsort(-c)
        sel[cond] = (SEEDS[o[0]], SEEDS[o[-1]])
        print(f"  {lab:12s} best seed {SEEDS[o[0]]:<5} ({c[o[0]]:+.2f} -> x{np.exp(-c[o[0]]):.2f} from M1)"
              f"   top-5 {[SEEDS[i] for i in o[:5]]}   worst seed {SEEDS[o[-1]]} (x{np.exp(-c[o[-1]]):.2f})")
    others()

    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    mice = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(mice, key=int)
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
    rng = np.random.default_rng(0)
    m1 = {m: analyse(np.stack([zscored(al[m][g]["m1_new"]) for g in gids[m]]), rng) for m in mice}
    kin = {m: analyse(np.stack([zscored(wk[m][g]["kin"]) for g in gids[m]]), rng) for m in mice}
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    net = {}
    for cond, prefix, _, _ in COLS:
        for s in sel[cond]:
            torch.manual_seed(s)
            U0, _ = inputs_for(cond, Xm[mice[0]][:1])
            n = CLS[TAG](U0.shape[-1], Mo).to(DEVICE)
            n.load_state_dict(torch.load(HERE / f"{prefix}_{TAG}_seed{s}.pt", map_location=DEVICE, weights_only=True))
            n.eval()
            for m in mice:
                U, off = inputs_for(cond, Xm[m])
                with torch.no_grad():
                    H = hidden(n, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
                net[(cond, s, m)] = analyse(np.stack([zscored(resample(h)) for h in H]), rng)

    fig, axes = plt.subplots(len(mice), 3, figsize=(10.5, 3.2 * len(mice)))
    for i, m in enumerate(mice):
        for j, (cond, _, lab, col) in enumerate(COLS):
            ax = axes[i, j]
            b, w = sel[cond]
            for P, st, c, lw, lb in ((m1[m][0], "-", "k", 2.6, "M1"), (kin[m][0], "--", "0.6", 1.3, "kinematics"),
                                     (net[(cond, w, m)][0], ":", col, 1.2, f"worst seed {w}"),
                                     (net[(cond, b, m)][0], "-", col, 2.0, f"best seed {b}")):
                P = P / (np.linalg.norm(P, axis=1).max() + 1e-12)
                ax.plot(P[:, 0], P[:, 1], st, color=c, lw=lw, label=lb)
                ax.plot(P[0, 0], P[0, 1], "o", color=c, ms=4)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#ccc")
            ax.set_title(f"M{m} · {lab}\nturns M1 {m1[m][1]:.2f} / best {net[(cond, b, m)][1]:.2f}"
                         f" / worst {net[(cond, w, m)][1]:.2f}", fontsize=8)
            if i == 0:
                ax.legend(fontsize=6.5, loc="upper left", frameon=False)
    fig.suptitle("Best vs worst seed (by tangling closeness to M1), GRU+MLP, reach-averaged trajectories\n"
                 "each system in its own top-2 PC plane, scaled to unit size; dot = reach start", fontsize=11)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"best_seed_trajectories.{ext}", dpi=130, bbox_inches="tight")
    print("saved figures_mouse_ephys/best_seed_trajectories.png/.svg")


def others():
    r = json.load(open(HERE / "arch_seeds.json"))["results"]
    print("\nBest by held-out task fit (kin-driven, lowest test MSE): " + "  ".join(
        f"{t} s{min((v['test'], s) for s, v in r[t].items() if s.isdigit())[1]}" for t in r))
    sr = json.load(open(HERE / "shared_rotation_seeds.json"))["nets"]
    print("Best by net turns closest to M1: " + "  ".join(
        f"{k.replace('|trained', '')} s{min(v, key=lambda x: x['dist'])['seed']}"
        for k, v in sr.items() if "|trained|" in k))
    try:
        mp = json.load(open(HERE / "seed_mean_p.json"))
        print("Best by mean p over metrics (seed_mean_p.json): " + "  ".join(
            f"{x['net'].replace('|trained', '')} s{x['seed']} ({x['mean_p']:.3f})" for x in mp["trained"][:5]))
    except Exception as e:                                                # noqa: BLE001
        print("seed_mean_p.json not readable:", e)


if __name__ == "__main__":
    main()
