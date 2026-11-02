"""
rotation_timecourse_figures.py
==============================
Figures for rotation_timecourse.py.

  profiles   mean omega(t) per mouse, M1 against the kinematics and the four
             networks. Shaded band is the s.e.m. over that mouse's reaches.
             This is "when in the reach does each system rotate".

  summary    three panels that together say why the M1<->model comparisons keep
             coming back null:
               a  net turns per reach -- how far around the plane a reach gets
               b  direction consistency -- the fraction of reaches turning the
                  dominant way. 1.0 means every reach rotates the same way;
                  0.5 means the system has no consistent direction at all
               c  profile correlations, vs M1 and vs the kinematics side by side

Run:  cd scripts/mouse_data && conda run -n myosuite python rotation_timecourse_figures.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIGDIR = HERE / "figures_mouse_ephys"; FIGDIR.mkdir(exist_ok=True)

ARCHS = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRUlin", "#4fa3d1"),
         ("pure_rnn", "pureRNN", "#8c6bb1"), ("mlp", "MLP", "#d1660d")]
M1COL, KINCOL = "#111111", "#888888"
SYS = ["m1", "kin"] + [t for t, _, _ in ARCHS]
LAB = {"m1": "M1", "kin": "kin", **{t: l for t, l, _ in ARCHS}}
COL = {"m1": M1COL, "kin": KINCOL, **{t: c for t, _, c in ARCHS}}


def profiles_figure(data, mice):
    ncol = 4
    nrow = int(np.ceil(len(mice) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.4 * nrow),
                             squeeze=False, sharex=True)
    for i, m in enumerate(mice):
        ax = axes[i // ncol][i % ncol]
        t = np.arange(data[m]["m1"]["omega"].shape[1])
        for sysk in SYS:
            W = data[m][sysk]["omega"]
            mu = W.mean(0)
            se = W.std(0) / np.sqrt(len(W))
            lw = 2.6 if sysk == "m1" else 1.4
            ls = "--" if sysk == "kin" else "-"
            ax.plot(t, mu, ls, color=COL[sysk], lw=lw, zorder=6 if sysk == "m1" else 3,
                    label=LAB[sysk])
            ax.fill_between(t, mu - se, mu + se, color=COL[sysk], alpha=.18, lw=0)
        ax.axhline(0, color="#bbb", lw=.8)
        n = len(data[m]["m1"]["omega"])
        ax.set_title(f"M{m}  (n={n} reaches)", fontsize=10)
        ax.grid(alpha=.2, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if i == 0:
            ax.legend(fontsize=7.5, frameon=False, ncol=2)
        if i % ncol == 0:
            ax.set_ylabel("angular velocity ω(t)\n(rad per step)", fontsize=9)
        if i // ncol == nrow - 1:
            ax.set_xlabel("time step within reach", fontsize=9)
    for j in range(len(mice), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("When does each system rotate?  mean angular velocity through the reach\n"
                 "one fixed plane per mouse per system · band = s.e.m. over reaches · "
                 "planes oriented so the dominant rotation is positive", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"rotation_timecourse_profiles.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print("Saved rotation_timecourse_profiles.png/.svg")


def summary_figure(data, res, mice):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4),
                             gridspec_kw={"width_ratios": [1.1, 1.0, 1.3]})

    # (a) net turns per reach
    ax = axes[0]
    for si, sysk in enumerate(SYS):
        vals = []
        for m in mice:
            turns = data[m][sysk]["omega"].sum(1) / (2 * np.pi)
            vals.append(turns)
        allv = np.concatenate(vals)
        jit = np.random.default_rng(0).uniform(-.18, .18, len(allv))
        ax.scatter(si + jit, allv, s=9, color=COL[sysk], alpha=.35, lw=0, zorder=3)
        ax.plot([si - .32, si + .32], [np.median(allv)] * 2, color="#111", lw=2.6,
                zorder=5)
    ax.axhline(0, color="#3a4149", lw=1.1)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9.5)
    ax.set_ylabel("net turns per reach  (cycles)", fontsize=9.5)
    ax.set_title("how far around the plane a reach gets\n"
                 "one point per reach, all mice pooled · bar = median", fontsize=10)

    # (b) direction consistency
    ax = axes[1]
    for si, sysk in enumerate(SYS):
        fr = [res["dominant_fraction"][m][sysk] for m in mice]
        jit = np.linspace(-.2, .2, len(fr))
        ax.scatter(si + jit, fr, s=60, color=COL[sysk], alpha=.85, lw=0, zorder=3)
        ax.plot([si - .32, si + .32], [np.median(fr)] * 2, color="#111", lw=2.6, zorder=5)
    ax.axhline(0.5, color="#c0392b", lw=1.2, ls="--")
    ax.text(len(SYS) - .5, .505, "no consistent direction", fontsize=8,
            color="#c0392b", ha="right", va="bottom")
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9.5)
    ax.set_ylim(.35, 1.05)
    ax.set_ylabel("fraction of reaches turning the dominant way", fontsize=9.5)
    ax.set_title("does the system rotate the SAME way every reach?\n"
                 "one point per mouse", fontsize=10)

    # (c) profile correlations vs M1 and vs kin
    ax = axes[2]
    width = .38
    for k, (ref, rlab) in enumerate((("m1", "vs M1"), ("kin", "vs kinematics"))):
        for a, (tag, alab, col) in enumerate(ARCHS):
            rs = [res["profile"][f"{ref}|{m}|{tag}"]["r"] for m in mice
                  if f"{ref}|{m}|{tag}" in res["profile"]]
            ps = [res["profile"][f"{ref}|{m}|{tag}"]["p"] for m in mice
                  if f"{ref}|{m}|{tag}" in res["profile"]]
            x = a + (k - .5) * width
            jit = np.linspace(-.12, .12, len(rs))
            sig = np.array(ps) < .05
            ax.scatter(x + jit[~sig], np.array(rs)[~sig], s=42,
                       facecolor="none", edgecolor=col, lw=1.1, zorder=3)
            ax.scatter(x + jit[sig], np.array(rs)[sig], s=48, color=col, lw=0, zorder=4)
            ax.plot([x - .16, x + .16], [np.median(rs)] * 2,
                    color="#111" if k else "#777", lw=2.4, zorder=5)
            if a == 0:
                ax.text(x, 1.12, rlab, fontsize=8.5, ha="center", color="#333")
    ax.axhline(0, color="#3a4149", lw=1.1)
    ax.set_xticks(range(len(ARCHS)))
    ax.set_xticklabels([l for _, l, _ in ARCHS], fontsize=9.5)
    ax.set_ylim(-1.05, 1.2)
    ax.set_ylabel("correlation of mean ω(t) profiles", fontsize=9.5)
    ax.set_title("do the rotation time courses match?\n"
                 "filled = beats the circular-shift null (p < 0.05)", fontsize=10)

    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8.5)
    fig.suptitle("Rotation through time: the networks track the movement, M1 does not — "
                 "and M1 has no consistent rotation direction across reaches",
                 fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"rotation_timecourse_summary.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print("Saved rotation_timecourse_summary.png/.svg")


def main():
    data = pickle.load(open(HERE / "rotation_timecourse_data.pkl", "rb"))
    res = json.load(open(HERE / "rotation_timecourse.json"))
    mice = res["mice"]
    profiles_figure(data, mice)
    summary_figure(data, res, mice)


if __name__ == "__main__":
    main()
