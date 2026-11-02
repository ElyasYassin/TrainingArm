"""
target_check_plot.py
====================
Visual check of the OpenSim tracking-target screen (target_check.json).

For flagged and clean reaches: the raw tracked paw (150 Hz video) and the
simulation's 50-frame target (adjusted_kinematics), as speed profiles and as
each axis z-scored (the two live in different coordinate frames, so shapes are
compared, not raw coordinates). The documented window starts at frame 34
(start_time_kinematics = 0.2267 s); the best-matching window is marked too.

Output: figures_mouse_ephys/target_check.png
Run:    cd scripts/mouse_data && python target_check_plot.py
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
K0 = 34
CHK = {o["gid"]: o for o in json.load(open(HERE / "target_check.json"))}


def bad(o):
    return not (o["r_doc"] >= 0.5 and 0.3 <= o["ratio"] <= 1.6)


def load(g):
    d = os.path.dirname(glob.glob(str(HERE / f"SimulationResults/*/adjusted_kinematics_{g}.csv"))[0])
    raw = np.genfromtxt(f"{d}/kinematics_{g}.csv", delimiter=",", names=True)
    P = np.column_stack([raw["paw_x"], raw["paw_y"], raw["paw_z"]])
    A = np.loadtxt(f"{d}/adjusted_kinematics_{g}.csv", delimiter=",")[:, 1:4]
    return P, A


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def main():
    rng = np.random.default_rng(4)
    flagged = [g for g, o in CHK.items() if o["v2"] and bad(o)]
    clean = [g for g, o in CHK.items() if o["v2"] and not bad(o)]
    pick = list(rng.choice(flagged, 8, replace=False)) + list(rng.choice(clean, 2, replace=False))
    fig, axes = plt.subplots(len(pick), 2, figsize=(14, 2.3 * len(pick)))
    for i, g in enumerate(pick):
        o = CHK[int(g)]
        P, A = load(int(g))
        sr = np.linalg.norm(np.diff(P, axis=0), axis=1)
        sa = np.linalg.norm(np.diff(A, axis=0), axis=1)
        n = len(sa)
        rs = [np.corrcoef(sr[k:k + n], sa)[0, 1] for k in range(len(sr) - n + 1)]
        kb = int(np.nanargmax(rs))
        ax = axes[i, 0]
        t = np.arange(len(sr))
        ax.plot(t, zs(sr), color="#888888", lw=1, label="raw paw speed (whole clip)")
        ax.plot(np.arange(K0, K0 + n), zs(sa), color="#b4436c", lw=2, label="target, at documented start")
        if kb != K0:
            ax.plot(np.arange(kb, kb + n), zs(sa), color="#2b8cbe", lw=1.4, ls="--",
                    label=f"target, best start (frame {kb}, r {rs[kb]:.2f})")
        ax.axvspan(K0, K0 + n, color="#f3d9e3", alpha=.4)
        ax.set_xlim(0, min(len(sr), 200))
        ax.set_title(f"gid {g} · M{o['mouse']} · {'FLAGGED' if bad(o) else 'clean'} · "
                     f"r at documented start {o['r_doc']:.2f} · speed ratio {o['ratio']:.2f}",
                     fontsize=9, color="#a1425a" if bad(o) else "#0d7a62")
        ax.set_yticks([])
        if i == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax = axes[i, 1]
        seg = P[K0:K0 + n + 1]
        for k, c in enumerate(("#d1660d", "#2b8cbe", "#4d9221")):
            ax.plot(zs(seg[:, k]), color=c, lw=1, alpha=.6)
            # best sign/axis match is unknown across frames: plot target axes as-is
            ax.plot(zs(A[:, k]), color=c, lw=2, ls="--")
        ax.set_title("z-scored position, documented window: raw (thin) vs target (dashed), "
                     "x / y / z", fontsize=8)
        ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(FIG / "target_check.png", dpi=110, bbox_inches="tight")
    print("Saved target_check.png; picked", [int(g) for g in pick])


if __name__ == "__main__":
    main()
