"""
tangling_figure.py
=================
Tangling figure in the same style as complex_eig_figure.py.

Tangling (Russo et al. 2018):  Q(t) = max_t'  ||xdot_t - xdot_t'||^2 / (||x_t - x_t'||^2 + eps)
High Q = trajectories pass close in state space while moving in different directions
(they "tangle"/cross). Low Q = smooth, untangled flow -- what rotational dynamics
produce. We report max Q; LOWER = cleaner/more rotational.

Panels:
  A. Concept -- tangled trajectories (paths cross with differing velocity): high Q.
  B. Concept -- untangled rotational trajectories (no crossings): low Q.
  C. Tangling LEVEL per system (log scale; M1/RNN/MLP), dots=mice, paired lines.
  D. Cross-mouse correlation MLP-M1 (log-log; Pearson + Spearman; M271 marked).
  E. Cross-mouse correlation RNN-M1.
  F. Cross-mouse correlation RNN-MLP -- the scale-confound check (two networks on
     the same kinematics; a high r here means the M1 correlations are largely a
     shared per-mouse scale nuisance, not shared structure).

Values read from cached resemblance_rows_full.pkl.
Run:  cd scripts/mouse_data && conda run -n myosuite python tangling_figure.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"
C_M1, C_RNN, C_MLP = "#444444", "#1f77b4", "#ff7f0e"
SYS = [("m1_new", "M1", C_M1), ("rnn", "RNN", C_RNN), ("mlp", "MLP", C_MLP)]


def tangled_concept(ax):
    # several curves that repeatedly cross -> high tangling
    x = np.linspace(-1.6, 1.6, 200)
    for ph, c in zip(np.linspace(0, np.pi, 5), plt.cm.Blues(np.linspace(0.4, 0.9, 5))):
        ax.plot(x, 0.9 * np.sin(2.2 * x + ph), color=c, lw=1.6)
    ax.plot(0.0, 0.0, "kx", ms=9, mew=1.6)
    ax.annotate("paths cross\n≠ velocities", (0.05, 0.62), fontsize=8.5, color="crimson")
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("A. Tangled → high Q", fontsize=11, loc="left")
    ax.text(0.03, 0.03, "Q large", transform=ax.transAxes, fontsize=8.5, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    for s in ax.spines.values():
        s.set_color("0.6")


def untangled_concept(ax):
    th = np.linspace(0, 2 * np.pi, 300)
    for r, c in zip([0.5, 0.8, 1.1, 1.4], plt.cm.Oranges(np.linspace(0.4, 0.9, 4))):
        ax.plot(r * np.cos(th), r * np.sin(th), color=c, lw=1.6)
        ax.annotate("", xy=(r * np.cos(0.4), r * np.sin(0.4)),
                    xytext=(r, 0), arrowprops=dict(arrowstyle="->", color=c, lw=1.4))
    ax.plot(0, 0, "k+", ms=9, mew=1.6)
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("B. Untangled (rotation) → low Q", fontsize=11, loc="left")
    ax.text(0.03, 0.03, "Q small", transform=ax.transAxes, fontsize=8.5, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    for s in ax.spines.values():
        s.set_color("0.6")


def level_panel(ax, rows):
    np.random.seed(0)
    vals = {k: np.array([r["vals"]["tangling"][k] for r in rows], float) for k, _, _ in SYS}
    for i in range(len(rows)):
        ax.plot([0, 1, 2], [vals["m1_new"][i], vals["rnn"][i], vals["mlp"][i]],
                color="0.8", lw=0.7, zorder=1)
    for x, (k, lab, c) in enumerate(SYS):
        a = vals[k]
        ax.scatter(x + np.random.uniform(-0.08, 0.08, len(a)), a, s=30, color=c,
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([x - 0.22, x + 0.22], [np.median(a)] * 2, color=c, lw=2.4, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["M1", "RNN", "MLP"])
    ax.set_ylabel("Tangling max Q  (log)", fontsize=10)
    ax.set_title("C. Tangling level  (bar = median)", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.2, ls="--", which="both")


def corr_panel(ax, rows, xk, yk, xlab, ylab, color, letter, mark="271"):
    mids = [r["mouse"] for r in rows]
    x = np.array([r["vals"]["tangling"][xk] for r in rows], float)
    y = np.array([r["vals"]["tangling"][yk] for r in rows], float)
    r, p = pearsonr(x, y); rho, ps = spearmanr(x, y)
    ax.scatter(x, y, s=55, color=color, edgecolor="white", linewidth=0.7, zorder=3)
    if mark in mids:
        i = mids.index(mark)
        ax.scatter(x[i], y[i], s=180, facecolors="none", edgecolors="crimson",
                   linewidths=1.8, zorder=4)
        ax.annotate(f"M{mark}", (x[i], y[i]), fontsize=8, color="crimson",
                    xytext=(6, 4), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"{xlab} tangling", fontsize=10)
    ax.set_ylabel(f"{ylab} tangling", fontsize=10)
    ax.set_title(f"{letter}. {xlab} vs {ylab}   r={r:+.2f} (p={p:.3f})\n"
                 f"Spearman ρ={rho:+.2f} (p={ps:.3f})", fontsize=10.5, loc="left")
    ax.grid(alpha=0.2, ls="--", which="both"); ax.spines[["top", "right"]].set_visible(False)


def slim_corr(ax, rows, xk, yk, xlab, ylab, color, drop="271"):
    rows = [r for r in rows if r["mouse"] != drop]           # exclude the outlier mouse
    x = np.array([r["vals"]["tangling"][xk] for r in rows], float)
    y = np.array([r["vals"]["tangling"][yk] for r in rows], float)
    r, p = pearsonr(x, y)
    ax.scatter(x, y, s=60, color=color, edgecolor="white", linewidth=0.7, zorder=3)
    sl, ic = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()])
    ax.plot(xs, sl*xs+ic, color=color if p < 0.05 else "0.6", lw=1.8, zorder=2)
    ax.set_xlabel(f"{xlab} tangling", fontsize=10)
    ax.set_ylabel(f"{ylab} tangling", fontsize=10)
    ax.set_title(f"{xlab} vs {ylab}   r={r:+.2f} (p={p:.3f})", fontsize=12, loc="left")
    ax.grid(alpha=0.2, ls="--"); ax.spines[["top", "right"]].set_visible(False)


def make_slim():
    rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    slim_corr(axes[0], rows, "mlp", "m1_new", "MLP", "M1", C_MLP)
    slim_corr(axes[1], rows, "rnn", "m1_new", "RNN", "M1", C_RNN)
    slim_corr(axes[2], rows, "rnn", "mlp", "RNN", "MLP", "#2ca02c")
    plt.tight_layout()
    for ext in ("png", "svg"):
        out = OUT / f"paper_tangling_slim.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight"); print(f"Saved {out}")
    plt.close(fig)


def main():
    rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    tangled_concept(axes[0, 0])
    untangled_concept(axes[0, 1])
    level_panel(axes[0, 2], rows)
    corr_panel(axes[1, 0], rows, "mlp", "m1_new", "MLP", "M1", C_MLP, "D")
    corr_panel(axes[1, 1], rows, "rnn", "m1_new", "RNN", "M1", C_RNN, "E")
    corr_panel(axes[1, 2], rows, "rnn", "mlp", "RNN", "MLP", "#2ca02c", "F")

    fig.suptitle("Tangling (Russo et al. 2018): what it is (A,B) and the RNN/MLP–M1 result (C–F)\n"
                 "n=8 mice · corrected reach-windowed M1 · max Q, LOWER = cleaner/more rotational",
                 fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "svg"):
        out = OUT / f"paper_tangling.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight"); print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    make_slim()
