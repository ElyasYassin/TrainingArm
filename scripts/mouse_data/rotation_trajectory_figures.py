"""
rotation_trajectory_figures.py
==============================
The actual trajectories behind rotation_timecourse.py -- every reach drawn in
its mouse's fixed 2-D plane, for M1, the kinematics and each network.

  all          rows = mice, columns = systems. Every reach of that mouse drawn
               in the plane fitted for that mouse and system, coloured by time
               (dark = reach start, bright = reach end), with a dot at the start.
               This is what "rotation" actually looks like in each system.

  direction    the same trajectories for M1 and two networks, but coloured by
               which way the reach turns: blue = the dominant direction,
               red = the opposite one. M1's near-chance direction consistency
               (0.56-0.64 in the best-powered mice) is the thing to look at.

Planes and orientation come from rotation_timecourse.plane_project, so these are
the same projections the angular-velocity analysis used.

Run:  cd scripts/mouse_data && conda run -n myosuite python rotation_trajectory_figures.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_timecourse import plane_project, ARCHS, MIN_REACHES   # noqa: E402
from reach_quality import keep_gids                                 # noqa: E402

FIGDIR = HERE / "figures_mouse_ephys"; FIGDIR.mkdir(exist_ok=True)
SYS = ["m1", "kin"] + [t for t, _, _ in ARCHS]
LAB = {"m1": "M1", "kin": "kinematics", **{t: l for t, l, _ in ARCHS}}
DIRMICE = ["M271", "M59", "M58", "M97"]     # best powered, least consistent M1


def load_projections():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    P, fr = {}, {}
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {})
                      if g in keep and g in al[m] and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        P[m], fr[m] = {}, {}
        for sysk in SYS:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            proj, f = plane_project([src[g][key] for g in gids])
            P[m][sysk], fr[m][sysk] = proj, f
        print(f"   M{m:<5} {len(gids):>3} reaches projected")
    return P, fr


def draw_time(ax, traj):
    """One reach, coloured dark -> bright along time."""
    pts = traj.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", lw=1.0, alpha=.75,
                        array=np.linspace(0, 1, len(segs)), zorder=3)
    ax.add_collection(lc)
    ax.plot(traj[0, 0], traj[0, 1], "o", ms=2.6, color="#222", zorder=4)


def all_figure(P, fr, mice):
    fig, axes = plt.subplots(len(mice), len(SYS),
                             figsize=(2.55 * len(SYS), 2.55 * len(mice)),
                             squeeze=False)
    for i, m in enumerate(mice):
        for j, sysk in enumerate(SYS):
            ax = axes[i][j]
            traj = P[m][sysk]
            for k in range(len(traj)):
                draw_time(ax, traj[k])
            lim = np.abs(traj).max() * 1.05
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.axhline(0, color="#ddd", lw=.6, zorder=1)
            ax.axvline(0, color="#ddd", lw=.6, zorder=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#bbb")
            if i == 0:
                # real data vs networks, spelled out -- the columns were being
                # confused for one another
                kind = ("RECORDED" if sysk == "m1" else
                        "INPUT" if sysk == "kin" else "NETWORK")
                ax.set_title(f"{LAB[sysk]}\n({kind})", fontsize=11,
                             color="#111" if sysk == "m1" else
                             ("#555" if sysk == "kin" else "#2b6cb0"),
                             fontweight="bold" if sysk == "m1" else "normal")
            if j == 0:
                ax.set_ylabel(f"M{m}\n({len(traj)} reaches)", fontsize=9.5)
            ax.text(.03, .03, f"{fr[m][sysk]:.2f}", transform=ax.transAxes,
                    fontsize=7.5, color="#c0392b" if fr[m][sysk] < .7 else "#555")
    fig.suptitle("Every reach in its mouse's fixed rotation plane   —   "
                 "LEFT column is recorded M1, the four right columns are "
                 "artificial networks\n"
                 "colour = time within the reach (dark start → bright end) · "
                 "dot = reach onset · number = fraction of reaches turning the "
                 "dominant way", fontsize=13, y=1.005)
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"rotation_trajectories_all.{ext}", dpi=140,
                    bbox_inches="tight")
    plt.close(fig)
    print("Saved rotation_trajectories_all.png/.svg")


def direction_figure(P, fr, mice):
    show = [m for m in mice if f"M{m}" in DIRMICE]
    cols = ["m1", "rnn", "mlp"]
    fig, axes = plt.subplots(len(show), len(cols),
                             figsize=(3.6 * len(cols), 3.6 * len(show)),
                             squeeze=False)
    for i, m in enumerate(show):
        for j, sysk in enumerate(cols):
            ax = axes[i][j]
            traj = P[m][sysk]
            ang = np.unwrap(np.arctan2(traj[..., 1], traj[..., 0]), axis=1)
            net = ang[:, -1] - ang[:, 0]
            for k in range(len(traj)):
                c = "#2b6cb0" if net[k] > 0 else "#c0392b"
                ax.plot(traj[k, :, 0], traj[k, :, 1], color=c, lw=1.0, alpha=.7,
                        zorder=3)
                ax.plot(traj[k, 0, 0], traj[k, 0, 1], "o", ms=3, color=c, zorder=4)
            lim = np.abs(traj).max() * 1.05
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.axhline(0, color="#ddd", lw=.6); ax.axvline(0, color="#ddd", lw=.6)
            ax.set_xticks([]); ax.set_yticks([])
            nfwd = int((net > 0).sum())
            ax.set_title(f"{LAB[sysk]} — {nfwd}/{len(net)} one way",
                         fontsize=10,
                         color="#c0392b" if nfwd / len(net) < .7 else "#222")
            if j == 0:
                ax.set_ylabel(f"M{m}", fontsize=12)
    fig.suptitle("Which way does each reach turn?\n"
                 "blue = dominant direction · red = the opposite · "
                 "the networks are almost all one colour, M1 is not", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"rotation_trajectories_direction.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print("Saved rotation_trajectories_direction.png/.svg")


def main():
    P, fr = load_projections()
    mice = sorted(P, key=int)
    all_figure(P, fr, mice)
    direction_figure(P, fr, mice)


if __name__ == "__main__":
    main()
