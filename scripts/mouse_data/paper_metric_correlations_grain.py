"""
paper_metric_correlations_grain.py
==================================
Pearson-r cross-correlation of the 5 rotation metrics (RGR variant) for the three
signal pairs RNN-MLP / MLP-M1 / RNN-M1, at THREE condition granularities:

    per-mouse        (n = 8 mice)
    8-reach chunks   (analyse_data per chunk)
    individual reach (geo_metrics: circulation + tangling ONLY; jPCA metrics
                      RGR/antisym/eig need >=3 conditions -> not defined per reach)

One stacked figure, Pearson r only, no shading. * p<0.05.  M1 = reach-windowed
(150 fps, z-scored); model hidden from arch_rnn.pt / arch_mlp.pt; paired by gid.

Run in the myosuite env:
    cd scripts/mouse_data && python paper_metric_correlations_grain.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data, OUT
from rotation_m1_rebuilt import m1_reach, _zscore
from rotation_m1_granularity import geo_metrics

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


def chunk_metrics(group, sig):
    return add_rgr(analyse_data({i: g[sig] for i, g in enumerate(group)}, TIMES))


def pear_grid(rows):
    """rows: list of dict with 'rnn'/'mlp'/'m1' metric dicts -> (R, Pp) grids."""
    R = np.full((len(PAIRS), len(METRICS)), np.nan)
    Pp = np.full_like(R, np.nan)
    for i, (a, b, _, _) in enumerate(PAIRS):
        for j, (key, _) in enumerate(METRICS):
            xa = np.array([r[a].get(key, np.nan) if r[a] else np.nan for r in rows], float)
            yb = np.array([r[b].get(key, np.nan) if r[b] else np.nan for r in rows], float)
            ok = np.isfinite(xa) & np.isfinite(yb)
            if ok.sum() >= 4:
                R[i, j], Pp[i, j] = pearsonr(xa[ok], yb[ok])
    return R, Pp


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    # per-reach trajectories paired by gid
    traj = {}
    for m in sorted(by_mouse, key=int):
        seq = []
        for gid in sorted(by_mouse[m]):
            M = m1_reach(m, gid)
            if M is None:
                continue
            X = by_mouse[m][gid][0]
            xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            seq.append({"rnn": rnn_h, "mlp": mlp_h, "m1": _zscore(resample(M))})
        if len(seq) >= 3:
            traj[m] = seq

    # ── build rows at each granularity ───────────────────────────────────────
    rows_mouse, rows_chunk, rows_reach = [], [], []
    for m, seq in traj.items():
        rows_mouse.append({k: chunk_metrics(seq, k) for k in ("rnn", "mlp", "m1")})
        for j in range(len(seq) // 8):
            grp = seq[j*8:(j+1)*8]
            rows_chunk.append({k: chunk_metrics(grp, k) for k in ("rnn", "mlp", "m1")})
        for d in seq:
            rows_reach.append({k: geo_metrics([d[k]]) for k in ("rnn", "mlp", "m1")})

    grains = [("Per-mouse", rows_mouse), ("8-reach chunks", rows_chunk),
              ("Individual reaches", rows_reach)]

    # print tables
    for name, rows in grains:
        R, Pp = pear_grid(rows)
        print(f"\n=== {name}  (n={len(rows)}) ===")
        print(f"{'pair':<9} " + " ".join(f"{l[:11]:>9}" for _, l in METRICS))
        for i, (_, _, pname, _) in enumerate(PAIRS):
            print(f"{pname:<9} " + " ".join(
                f"{R[i,j]:+.2f}{'*' if (np.isfinite(Pp[i,j]) and Pp[i,j]<0.05) else ' '}"
                if np.isfinite(R[i, j]) else f"{'n/a':>5}" for j in range(len(METRICS))))

    # ── figure: 3 stacked panels, Pearson r only ─────────────────────────────
    x = np.arange(len(METRICS)); w = 0.26
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)
    for ax, (name, rows) in zip(axes, grains):
        R, Pp = pear_grid(rows)
        for i, (_, _, pname, col) in enumerate(PAIRS):
            xpos = x + (i - 1) * w
            ax.bar(xpos, np.nan_to_num(R[i]), w, color=col, label=pname, zorder=3)
            for j in range(len(METRICS)):
                if np.isfinite(Pp[i, j]) and Pp[i, j] < 0.05:
                    yv = R[i, j]
                    ax.text(xpos[j], yv + (0.04 if yv >= 0 else -0.12), "*",
                            ha="center", fontsize=13, color=col)
                if not np.isfinite(R[i, j]):
                    ax.text(xpos[j], 0.0, "n/a", ha="center", va="center",
                            fontsize=7, color="0.6", rotation=90)
        ax.axhline(0, color="gray", lw=0.9); ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("Pearson r", fontsize=11)
        ax.set_title(f"{name}  (n={len(rows)})", fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, ls="--")
    axes[0].legend(frameon=False, ncol=3, loc="upper center", fontsize=10)
    axes[-1].set_xticks(x); axes[-1].set_xticklabels([l for _, l in METRICS], fontsize=10)
    fig.suptitle("Cross-correlation of rotation metrics (RGR variant), Pearson r — "
                 "RNN–MLP / MLP–M1 / RNN–M1 across granularities", fontsize=13)
    plt.tight_layout()
    out = OUT / "paper_metric_correlations_grain.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
