"""
delay50_extremes.py
===================
The two mice that carry the delay-50 tangling correlation: M271 (lowest
tangling in every system) and M97 (highest). Same reach-averaged pipeline as
delay50_corr_scatter.py.

  slope   tangling of M271 vs M97 for M1, the kinematics, and every delay-50
          network (20 seeds, trained and untrained): one line per seed
  traj    PC1-PC2 of the reach-averaged trajectory (range-normalised, as fed to
          tangling), M271 vs M97: M1, kinematics, and per architecture the
          median-tangling seed, trained and untrained (same initial weights)

Also prints the muscle-fit R2 of trained vs untrained nets (check that the
untrained nets really are untrained: no gradient step, readout at init).

Output: figures_mouse_ephys/delay50_extremes_{slope,traj}.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python delay50_extremes.py
"""
from __future__ import annotations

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

from metrics_vs_untrained import SEEDS, UNTR                           # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import CLS, inputs_for                           # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from lstm_compare import load_data, run_net                            # noqa: E402
from delay50_corr_scatter import ARCH, lstm_values                     # noqa: E402

COND = "fb50only"
PAIR = ["271", "97"]
MCOL = {"271": "#1b7837", "97": "#c51b7d"}
OUTD = HERE / "figures_mouse_ephys"


def tang(A):
    return tangling(A, 6, 0.1, "median")


def pcs(A):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:2].T


def main():
    V = pickle.load(open(HERE / "metrics_vs_untrained_vals.pkl", "rb"))
    mice = V["mice"]
    V["net"].update(lstm_values(mice))
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    nets = pickle.load(open(HERE / "tangling_seed_cache.pkl", "rb"))
    _, _, Xm, Mo = load_data()

    def trajs(tr, tag, s):
        t = tag if tr == "trained" else UNTR.get(tag, tag)
        if tag == "lstm":
            return run_net(COND, "lstm", s, tr == "trained", mice, Xm, Mo)[0]
        return nets[(COND, tr, t, s)]

    def tval(tr, tag, s, m):
        t = tag if tr == "trained" else UNTR.get(tag, tag)
        return V["net"][(COND, tr, t, s)][m]["tangling"]

    slope_figure(V, c, tval)
    traj_figure(V, c, trajs, tval)
    fit_check(mice, Xm, Mo)


def slope_figure(V, c, tval):
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x0 = 0
    ticks, labs = [], []
    for name, a, b in (("M1", V["M1"]["271"]["tangling"], V["M1"]["97"]["tangling"]),
                       ("kinematics\n(input)", tang(c["sys"]["kinematics"]["271"]),
                        tang(c["sys"]["kinematics"]["97"]))):
        ax.plot([x0, x0 + .6], [a, b], "-o", color="k", lw=2, ms=6)
        ticks.append(x0 + .3), labs.append(name)
        x0 += 1.3
    for tag, lab, col in ARCH:
        for tr, dx, ls in (("untrained", 0, "--"), ("trained", .75, "-")):
            n_up = 0
            for s in SEEDS:
                a, b = tval(tr, tag, s, "271"), tval(tr, tag, s, "97")
                n_up += b > a
                ax.plot([x0 + dx, x0 + dx + .6], [a, b], ls, color=col, lw=.9,
                        alpha=.45 if tr == "trained" else .3, marker="o", ms=2.5,
                        mfc=col if tr == "trained" else "white")
            ax.text(x0 + dx + .3, 1.02, f"{n_up}/20\nup", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=7, color=col)
        ticks.append(x0 + .675), labs.append(f"{lab}\nuntrained | trained")
        x0 += 1.9
    ax.set_yscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("tangling (Russo Q, median over t)")
    ax.set_title("Delay 50 — M271 (left end of each line) vs M97 (right end)\n"
                 "one line per seed; dashed = untrained (same initial weights, never trained)",
                 fontsize=11, loc="left", pad=28)
    ax.grid(alpha=.2, axis="y", which="both")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"delay50_extremes_slope.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def traj_panel(ax, A_by_m, tv, title):
    for m in PAIR:
        P = pcs(A_by_m[m])
        ax.plot(P[:, 0], P[:, 1], "-", color=MCOL[m], lw=1.8, label=f"M{m}  Q={tv[m]:.3f}")
        ax.plot(*P[0], "o", color=MCOL[m], ms=5)
        ax.annotate("", P[-1], P[-3], arrowprops=dict(arrowstyle="->", color=MCOL[m], lw=1.5))
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_aspect("equal", "datalim")


def traj_figure(V, c, trajs, tval):
    fig, axes = plt.subplots(len(ARCH) + 1, 2, figsize=(7.4, 3.0 * (len(ARCH) + 1)))
    traj_panel(axes[0][0], c["sys"]["M1"], {m: V["M1"][m]["tangling"] for m in PAIR}, "M1")
    traj_panel(axes[0][1], c["sys"]["kinematics"],
               {m: tang(c["sys"]["kinematics"][m]) for m in PAIR}, "kinematics (network input, pre-delay)")
    for i, (tag, lab, col) in enumerate(ARCH, 1):
        med = [np.median([tval("trained", tag, s, m) for m in V["mice"]]) for s in SEEDS]
        s = SEEDS[int(np.argsort(med)[len(med) // 2])]
        for j, tr in enumerate(("untrained", "trained")):
            A = trajs(tr, tag, s)
            traj_panel(axes[i][j], A, {m: tval(tr, tag, s, m) for m in PAIR},
                       f"{lab} seed {s} — {tr}")
            axes[i][j].title.set_color(col)
    fig.suptitle("Delay 50, PC1–PC2 of the reach-averaged trajectory\n"
                 "M271 vs M97 (dot = start, arrow = end); Q = tangling", fontsize=11, y=1.012)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"delay50_extremes_traj.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fit_check(mice, Xm, Mo):
    """Muscle R2 of untrained vs trained nets: untrained must be ~no fit."""
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    gid = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {}))
           for m in mice}                                        # = lstm_compare.load_data
    del al, wk
    print("\nMuscle-fit R2 on all analysed reaches, delay 50 (seeds 42, 1, 7):")
    from lstm_compare import PREFIX
    for tag, lab, _ in ARCH:
        out = []
        for trained in (False, True):
            r2s = []
            for s in (42, 1, 7):
                torch.manual_seed(s)
                np.random.seed(s)
                t = tag if trained else UNTR.get(tag, tag)
                U0, _ = inputs_for(COND, Xm[mice[0]][:1])
                n = CLS[t](U0.shape[-1], Mo).to(DEVICE)
                if trained:
                    n.load_state_dict(torch.load(HERE / f"{PREFIX[COND]}_{t}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                n.eval()
                Y, P = [], []
                for m in mice:
                    gids = gid[m]
                    U, off = inputs_for(COND, Xm[m])
                    with torch.no_grad():
                        P.append(n(torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:])
                    Y.append(np.stack([bm[m][g][1] for g in gids]))
                Y, P = np.concatenate(Y), np.concatenate(P)
                r2s.append(1 - np.sum((Y - P) ** 2) / np.sum((Y - Y.mean((0, 1))) ** 2))
            out.append(np.mean(r2s))
        print(f"  {lab:12s} untrained R2 {out[0]:+.2f}   trained R2 {out[1]:+.2f}")


if __name__ == "__main__":
    main()
