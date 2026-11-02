"""
arch_m1_corr.py
===============
Pairwise rotational-dynamics correlation among the three population signals:
    RNN hidden  ·  MLP hidden  ·  real M1
across the 8 sim mice, for each of the 5 rotation metrics.

M1 metrics come from rotation_metrics.analyse on jpca_mouse_ephys/mouse_*_neural.mat
(same source as rotation_metrics_corr.py). RNN/MLP hidden metrics are computed
exactly as in arch_rotation_corr.py (per-mouse reaches = jPCA conditions, best-8).

For each pair (RNN-M1, MLP-M1, RNN-MLP) and each metric, correlate across mice
(Pearson + Spearman). One scatter panel per metric, one figure per pair.

Run in the myosuite env (after arch_train.py):
    cd scripts/mouse_data && python arch_m1_corr.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, MAT_DIR
from arch_rotation_corr import load_models, mouse_metrics, METRICS
from rotation_metrics import analyse, OUT

HERE = Path(__file__).parent

# pair key -> (signal A, signal B, label, filename)
PAIRS = [
    ("rnn", "m1",  "RNN hidden vs M1",  "metric_corr_rnn_m1.png"),
    ("mlp", "m1",  "MLP hidden vs M1",  "metric_corr_mlp_m1.png"),
    ("rnn", "mlp", "RNN hidden vs MLP", "metric_corr_rnn_mlp.png"),
]
LABELS = {"rnn": "RNN hidden", "mlp": "MLP hidden", "m1": "M1"}


def pair_figure(rows, a, b, title, fname):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    summary = []
    for ax, (key, label) in zip(axes, METRICS):
        xa = np.array([r[a][key] for r in rows], float)
        yb = np.array([r[b][key] for r in rows], float)
        ok = np.isfinite(xa) & np.isfinite(yb)
        xa, yb = xa[ok], yb[ok]
        ids = [r["mouse"] for r, o in zip(rows, ok) if o]

        for xv, yv, mid in zip(xa, yb, ids):
            ax.scatter(xv, yv, s=55, color="#3182bd", zorder=3)
            ax.annotate(f"M{mid}", (xv, yv), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        r_p = p_p = rho = p_s = np.nan
        if len(xa) >= 3:
            r_p, p_p = pearsonr(xa, yb)
            rho, p_s = spearmanr(xa, yb)
            sl, ic = np.polyfit(xa, yb, 1)
            xs = np.array([xa.min(), xa.max()])
            ax.plot(xs, sl * xs + ic, color="crimson", lw=1.3, zorder=2)
        ax.set_title(f"{label}\nPearson r={r_p:.2f} (p={p_p:.3f})   "
                     f"Spearman ρ={rho:.2f} (p={p_s:.3f})", fontsize=10)
        ax.set_xlabel(f"{LABELS[a]} {label}", fontsize=9)
        ax.set_ylabel(f"{LABELS[b]} {label}", fontsize=9)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.2, ls="--")
        summary.append((label, len(xa), r_p, p_p, rho, p_s))

    axes[-1].set_visible(False)
    fig.suptitle(f"{title} — rotational metrics, per-mouse "
                 f"(n={len(rows)} sim mice, best-8)", fontsize=13)
    plt.tight_layout()
    out = OUT / fname
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")
    return summary


def print_summary(title, summary):
    print(f"\n=== {title} ===")
    print(f"{'metric':<26} {'n':>3} {'Pearson r':>10} {'p':>7} {'Spearman':>9} {'p':>7}")
    for label, n, r_p, p_p, rho, p_s in summary:
        print(f"{label:<26} {n:>3} {r_p:>10.2f} {p_p:>7.3f} {rho:>9.2f} {p_s:>7.3f}")


def main():
    OUT.mkdir(exist_ok=True)
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)

    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    input_size, output_size = any_reach[0].shape[1], any_reach[1].shape[1]

    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(input_size, output_size)
    print(f"Loaded RNN + MLP (input={input_size}, output={output_size})\n")

    rows = []
    for m in sorted(by_mouse, key=int):
        res = mouse_metrics(by_mouse[m], scaler, models)
        if res is None or res["rnn"] is None or res["mlp"] is None:
            print(f"  M{m}: skipped (model metrics failed)"); continue
        mat = MAT_DIR / f"mouse_{m}_neural.mat"
        if not mat.exists():
            print(f"  M{m}: no neural .mat, skipped"); continue
        try:
            m1 = analyse(mat)
        except Exception as e:
            print(f"  M{m}: M1 analyse failed ({e}), skipped"); continue
        if m1 is None:
            print(f"  M{m}: M1 analyse returned None, skipped"); continue
        rows.append({"mouse": m, "rnn": res["rnn"], "mlp": res["mlp"], "m1": m1})
        print(f"  M{m}: rnn_circ={res['rnn']['circ']:.3f}  "
              f"mlp_circ={res['mlp']['circ']:.3f}  m1_circ={m1['circ']:.3f}")

    print(f"\n{len(rows)} mice usable.")
    if len(rows) < 3:
        print("Not enough mice for correlation."); return

    for a, b, title, fname in PAIRS:
        summary = pair_figure(rows, a, b, title, fname)
        print_summary(title, summary)


if __name__ == "__main__":
    main()
