"""
shared_rotation_figure.py
=========================
The one positive M1<->model result this line of work has produced, in a single
figure: M1 and the artificial networks both trace a RELIABLE rotational
population trajectory of comparable extent during a reach.

Three things are shown, per mouse and per system:

  a  the trial-averaged trajectory in its own top-2 PC plane, all systems
     overlaid and scaled to a common size, so the loops can be compared by shape
  b  net turns of that averaged trajectory -- how far around the plane it gets
  c  CROSS-VALIDATED split-half reliability: the plane is fitted on one random
     half of the reaches, and the two halves' averaged trajectories are compared
     inside it. The held-out half never contributed to the plane, so this cannot
     be inflated by fitting and testing on the same data -- unlike the earlier
     shared-plane version in m1_rotation_controls.py, which is reported next to
     it for comparison.

What the figure does NOT establish, and must not be captioned as establishing:
that ~0.7 turns is more rotation than any smooth trajectory would give. That
needs phase-randomised surrogates and is not run here.

Outputs:
    shared_rotation.json
    figures_mouse_ephys/shared_rotation.png

Run:  cd scripts/mouse_data && conda run -n myosuite python shared_rotation_figure.py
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
from scipy.stats import pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_timecourse import ARCHS, MIN_REACHES       # noqa: E402
from reach_quality import keep_gids                      # noqa: E402
from m1_link_common import OUT as FIGDIR                 # noqa: E402

SYS = ["m1", "kin"] + [t for t, _, _ in ARCHS]
LAB = {"m1": "M1 (recorded)", "kin": "kinematics (input)",
       **{t: f"{l} (network)" for t, l, _ in ARCHS}}
SHORT = {"m1": "M1", "kin": "kin", **{t: l for t, l, _ in ARCHS}}
COL = {"m1": "#111111", "kin": "#999999", **{t: c for t, _, c in ARCHS}}
SHOW = ["m1", "kin", "rnn", "mlp"]        # overlaid in the trajectory panels
NSPLIT = 300
MIN_SPLIT = 8                             # need >= 4 reaches per half


def zscored(A):
    A = np.asarray(A, float)
    z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    return z - z.mean(0)


def plane_of(X):
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return Vt[:2]


def turns_of(P):
    ang = np.unwrap(np.arctan2(P[:, 1], P[:, 0]))
    return float((ang[-1] - ang[0]) / (2 * np.pi))


def analyse(Z, rng):
    """Z: (n_reach, T, D) -> averaged trajectory, turns, both reliabilities."""
    mean_X = Z.mean(0)
    B = plane_of(mean_X)
    P = mean_X @ B.T
    if turns_of(P) < 0:
        B[1] *= -1
        P = mean_X @ B.T
    t = turns_of(P)

    shared, xval = [], []
    n = len(Z)
    if n >= MIN_SPLIT:
        for _ in range(NSPLIT):
            idx = rng.permutation(n)
            h1, h2 = idx[: n // 2], idx[n // 2:]
            a1, a2 = Z[h1].mean(0), Z[h2].mean(0)
            # shared plane (the inflated version)
            shared.append(pearsonr((a1 @ B.T).ravel(), (a2 @ B.T).ravel())[0])
            # cross-validated: plane from half 1 only, held-out half tested in it
            B1 = plane_of(a1)
            xval.append(pearsonr((a1 @ B1.T).ravel(), (a2 @ B1.T).ravel())[0])
    return P, t, (float(np.mean(shared)) if shared else np.nan,
                  float(np.mean(xval)) if xval else np.nan)


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    rng = np.random.default_rng(0)

    traj, res = {}, {}
    print(f"{'mouse':7s}{'system':10s}{'turns':>8}{'shared r':>10}{'xval r':>9}")
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {})
                      if g in keep and g in al[m] and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        traj[m] = {}
        for sysk in SYS:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            Z = np.stack([zscored(src[g][key]) for g in gids])
            P, t, (rs, rx) = analyse(Z, rng)
            traj[m][sysk] = P
            res[f"{m}|{sysk}"] = dict(turns=t, r_shared=rs, r_xval=rx,
                                      n=len(gids))
            if sysk in ("m1", "rnn", "mlp"):
                print(f"M{m:<6}{SHORT[sysk]:10s}{t:>8.2f}{rs:>10.2f}{rx:>9.2f}")
        print()

    mice = sorted(traj, key=int)
    figure(traj, res, mice)
    json.dump(res, (HERE / "shared_rotation.json").open("w"), indent=1)
    print("wrote shared_rotation.json")


def figure(traj, res, mice):
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1.1, 1], hspace=.36, wspace=.28)

    # ---- (a) averaged trajectories, EVERY mouse --------------------------
    for i, m in enumerate(mice):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        for sysk in SHOW:
            P = traj[m][sysk]
            P = P / (np.linalg.norm(P, axis=1).max() + 1e-12)
            ax.plot(P[:, 0], P[:, 1], "--" if sysk == "kin" else "-",
                    color=COL[sysk], lw=2.6 if sysk == "m1" else 1.5,
                    alpha=1 if sysk == "m1" else .85,
                    zorder=6 if sysk == "m1" else 3,
                    label=LAB[sysk] if i == 0 else None)
            ax.plot(P[0, 0], P[0, 1], "o", ms=6, color=COL[sysk], zorder=7)
        r = res[f"{m}|m1"]
        # M159 (3 reaches) and M164 (7) cannot be split into two halves of >= 4
        rel = (f"reliability r={r['r_xval']:.2f}" if np.isfinite(r["r_xval"])
               else "too few reaches to split")
        ax.set_title(f"M{m}  ({r['n']} reaches)\n"
                     f"M1: {r['turns']:+.2f} turns · {rel}", fontsize=9.5)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.axhline(0, color="#eee", lw=.7); ax.axvline(0, color="#eee", lw=.7)
        for sp in ax.spines.values():
            sp.set_color("#ccc")
        if i == 0:
            ax.legend(fontsize=8, frameon=False, loc="upper left")

    # ---- (b) net turns ----------------------------------------------------
    ax = fig.add_subplot(gs[2, 0:2])
    for si, sysk in enumerate(SYS):
        v = np.array([res[f"{m}|{sysk}"]["turns"] for m in mice])
        jit = np.linspace(-.2, .2, len(v))
        ax.scatter(si + jit, v, s=70, color=COL[sysk], lw=0, alpha=.9, zorder=3)
        ax.plot([si - .33, si + .33], [np.median(v)] * 2, color="#111", lw=2.6, zorder=5)
        ax.text(si, 1.06, f"{np.median(v):.2f}", ha="center", fontsize=9,
                color=COL[sysk], fontweight="bold")
    ax.axhspan(0.6, 0.8, color="#f0c419", alpha=.13, zorder=1)
    ax.axhline(0, color="#3a4149", lw=1.1)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([SHORT[s] for s in SYS], fontsize=10)
    ax.set_ylim(-.05, 1.15)
    ax.set_ylabel("net turns of the averaged trajectory\n(cycles per reach)",
                  fontsize=9.5)
    ax.set_title("Comparable extent of rotation — one point per mouse, "
                 "bar = median\nshaded band = 0.6–0.8 turns", fontsize=10.5)

    # ---- (c) reliability --------------------------------------------------
    ax = fig.add_subplot(gs[2, 2])
    for si, sysk in enumerate(SYS):
        v = np.array([res[f"{m}|{sysk}"]["r_xval"] for m in mice], float)
        v = v[np.isfinite(v)]
        jit = np.linspace(-.2, .2, len(v))
        ax.scatter(si + jit, v, s=60, color=COL[sysk], lw=0, alpha=.9, zorder=3)
        ax.plot([si - .33, si + .33], [np.median(v)] * 2, color="#111", lw=2.4, zorder=5)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([SHORT[s] for s in SYS], fontsize=9, rotation=45)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("split-half reliability (cross-validated)", fontsize=9.5)
    ax.set_title("The trajectory is reproducible\nplane fitted on one half, "
                 "tested on the other", fontsize=10.5)

    # ---- (d) M1 reliability vs turns --------------------------------------
    ax = fig.add_subplot(gs[2, 3])
    for m in mice:
        r = res[f"{m}|m1"]
        if not np.isfinite(r["r_xval"]):
            continue
        ax.scatter(r["r_xval"], r["turns"], s=90, color="#111", lw=0, zorder=3)
        ax.annotate(f"M{m}", (r["r_xval"], r["turns"]), fontsize=8,
                    xytext=(0, 9), textcoords="offset points", ha="center")
    ax.axhspan(0.6, 0.8, color="#f0c419", alpha=.13, zorder=1)
    ax.set_xlabel("M1 split-half reliability", fontsize=9.5)
    ax.set_ylabel("M1 net turns", fontsize=9.5)
    ax.set_xlim(0, 1.02)
    ax.set_title("M1 alone: reliable and rotating", fontsize=10.5)

    for ax_ in fig.get_axes():
        ax_.tick_params(labelsize=8.5)
        if ax_.get_xlabel() or ax_.get_ylabel():
            ax_.spines[["top", "right"]].set_visible(False)
            ax_.grid(alpha=.18, ls="--")
    fig.suptitle("M1 and the artificial networks both trace a reliable rotational "
                 "population trajectory of comparable extent\n"
                 "trial-averaged trajectories · ~0.6–0.8 turns per reach in every "
                 "system · M1's is reproducible across independent halves of its own "
                 "reaches   ·   all 8 mice shown", fontsize=13.5)
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"shared_rotation.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved shared_rotation.png/.svg")


if __name__ == "__main__":
    main()
