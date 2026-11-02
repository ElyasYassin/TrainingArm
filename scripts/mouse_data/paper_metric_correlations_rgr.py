"""
paper_metric_correlations_rgr.py
================================
Same as paper_metric_correlations.py but the first metric is RGR = R2_skew/R2_full
(the original rotation-generation ratio) instead of absolute R2_skew.

Cross-mouse correlation of [RGR, Antisymmetry, Complex-eig, Tangling, Circulation]
for RNN-MLP, MLP-M1, RNN-M1 (n=8 mice, reach-windowed z-scored M1).

NB: RGR divides by R2_full, which for M1 is ~0.12 (often <0.1) on this single-
direction data -> RGR is the least stable column (see [[m1-raster-alignment-artifact]]).

Run in the myosuite env:
    cd scripts/mouse_data && python paper_metric_correlations_rgr.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice
from arch_rotation_corr import load_models, mouse_metrics
from rotation_m1_rebuilt import m1_metrics_rebuilt
from rotation_metrics import OUT

HERE = Path(__file__).parent
EPS = 1e-6
PAIRS = [("rnn", "mlp", "RNN–MLP", "#2ca02c"),
         ("mlp", "m1",  "MLP–M1",  "#ff7f0e"),
         ("rnn", "m1",  "RNN–M1",  "#1f77b4")]
METRICS = [("rgr", "RGR"), ("antisym", "Antisymmetry"),
           ("eigscore", "Complex-eig"), ("tangling", "Tangling"),
           ("circ", "Plane circulation")]


def add_rgr(met):
    if met is None:
        return None
    sk, fl = met.get("r2_skew", np.nan), met.get("r2_full", np.nan)
    met = dict(met)
    met["rgr"] = sk / fl if (np.isfinite(fl) and fl > EPS) else np.nan
    return met


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    rows = []
    for m in sorted(by_mouse, key=int):
        res = mouse_metrics(by_mouse[m], scaler, models)
        if res is None or res["rnn"] is None or res["mlp"] is None:
            continue
        m1, _ = m1_metrics_rebuilt(m, list(by_mouse[m].keys()))
        if m1 is None:
            continue
        rows.append({"mouse": m,
                     "rnn": add_rgr(res["rnn"]), "mlp": add_rgr(res["mlp"]),
                     "m1": add_rgr(m1)})
    print(f"{len(rows)} mice usable")
    print("M1 R²_full per mouse (RGR denominator):",
          {r["mouse"]: round(r["m1"]["r2_full"], 3) for r in rows}, "\n")

    P = np.full((len(PAIRS), len(METRICS)), np.nan); Pp = np.full_like(P, np.nan)
    S = np.full_like(P, np.nan); Sp = np.full_like(P, np.nan)
    for i, (a, b, _, _) in enumerate(PAIRS):
        for j, (key, _) in enumerate(METRICS):
            xa = np.array([r[a][key] for r in rows], float)
            yb = np.array([r[b][key] for r in rows], float)
            ok = np.isfinite(xa) & np.isfinite(yb)
            if ok.sum() >= 3:
                P[i, j], Pp[i, j] = pearsonr(xa[ok], yb[ok])
                S[i, j], Sp[i, j] = spearmanr(xa[ok], yb[ok])

    labels = [lab for _, lab in METRICS]
    print(f"{'pair':<9} " + " ".join(f"{l[:9]:>13}" for l in labels))
    for i, (_, _, name, _) in enumerate(PAIRS):
        print(f"{name:<9} " + " ".join(
            f"{P[i,j]:+.2f}{'*' if Pp[i,j]<0.05 else ' '}/{S[i,j]:+.2f}{'*' if Sp[i,j]<0.05 else ' '}"
            for j in range(len(METRICS))))

    x = np.arange(len(METRICS)); w = 0.26
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, R, Rp, tag in ((axes[0], P, Pp, "Pearson r"),
                           (axes[1], S, Sp, "Spearman ρ")):
        for i, (_, _, name, col) in enumerate(PAIRS):
            xpos = x + (i - 1) * w
            ax.bar(xpos, R[i], w, color=col, label=name, zorder=3)
            for j in range(len(METRICS)):
                if np.isfinite(Rp[i, j]) and Rp[i, j] < 0.05:
                    yv = R[i, j]
                    ax.text(xpos[j], yv + (0.04 if yv >= 0 else -0.12),
                            "*", ha="center", fontsize=14, color=col)
        ax.axhline(0, color="gray", lw=0.9); ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel(tag, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, ls="--")
    # shade the RGR column to flag instability
    for ax in axes:
        ax.axvspan(-0.5, 0.5, color="0.9", zorder=0)
    axes[0].legend(frameon=False, ncol=3, loc="upper center", fontsize=10)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=10)
    axes[0].set_title("Cross-mouse correlation of rotation metrics (RGR variant) — "
                      "RNN–MLP, MLP–M1, RNN–M1  (n=8, reach-windowed M1;  * p<0.05)\n"
                      "shaded RGR column = unstable (M1 R²_full≈0.12 denominator)",
                      fontsize=11)
    plt.tight_layout()
    out = OUT / "paper_metric_correlations_rgr.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
