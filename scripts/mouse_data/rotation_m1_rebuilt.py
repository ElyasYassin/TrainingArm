"""
rotation_m1_rebuilt.py
======================
Re-run the M1 rotational-dynamics comparison on REACH-WINDOWED M1 rasters, to
test whether the M1 rotation results in [[m1-model-rgr-no-correlation]] survive
once the alignment defect ([[m1-raster-alignment-artifact]]) is fixed.

Old pipeline: rotation metrics on jpca_mouse_ephys/mouse_*_neural.mat, which is a
+/-1 s / 40 ms window centred on reachMax, cropped to [-0.3,0.3] s -> a 0.6 s
window dominated by pre/post-reach baseline (reach is only ~0.26 s).

Here: build M1 directly from raw spikes (df_neural.json) windowed to each reach's
true [reachInit,reachEnd] interval (150 fps key), 10 ms bins + Gaussian smoothing,
resampled to T=50. Conditions are the SAME reaches the RNN/MLP see (paired by gid).
The 5 rotation metrics come from the identical rotation_metrics.analyse_data code.

Outputs: per-mouse OLD vs NEW M1 metrics, and the RNN-M1 / MLP-M1 cross-mouse
correlations computed BOTH ways (old .mat M1 and rebuilt M1).

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_m1_rebuilt.py
"""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, MAT_DIR
from arch_rotation_corr import (
    load_models, mouse_metrics, resample, METRICS, TIMES,
)
from rotation_metrics import analyse, analyse_data, OUT

HERE = Path(__file__).parent
FPS, BIN, SIG_BINS, T_FIXED = 150.0, 0.010, 2, 50

# ---- df_reaches reach windows + df_neural spikes ---------------------------
raw = json.load(open(HERE / "df_reaches.json"))
reach_win = {}
for k in raw["index"]:
    gid = int(raw["index"][k])
    em = float(raw["reachMax_ephys"][k])
    rmax = float(raw["reachMax"][k])
    reach_win[gid] = (em + (float(raw["reachInit"][k]) - rmax) / FPS,
                      em + (float(raw["reachEnd"][k])  - rmax) / FPS)

nj = json.load(open(HERE / "df_neural.json"))
spikes_by_mouse = defaultdict(list)
for uk in nj["times"]:
    spikes_by_mouse[str(int(nj["mouse"][uk]))].append(np.asarray(nj["times"][uk], float))


def m1_reach(mouse, gid):
    win = reach_win.get(gid)
    if win is None or not (win[1] > win[0]):
        return None
    edges = np.arange(win[0], win[1] + BIN, BIN)
    if len(edges) < 6:
        return None
    units = spikes_by_mouse[mouse]
    M = np.empty((len(edges) - 1, len(units)))
    for j, sp in enumerate(units):
        c, _ = np.histogram(sp, bins=edges)
        M[:, j] = c / BIN
    return gaussian_filter1d(M, SIG_BINS, axis=0) if SIG_BINS > 0 else M


def _zscore(M):
    """Per-neuron z-score over time, matching prepare_mouse_data_for_jpca."""
    return (M - M.mean(0, keepdims=True)) / (M.std(0, keepdims=True) + 1e-10)


def m1_metrics_rebuilt(mouse, gids):
    """Reach-windowed M1 rotation metrics over the given reaches (z-scored)."""
    dbc = {}
    for ci, gid in enumerate(sorted(gids)):
        M = m1_reach(mouse, gid)
        if M is not None:
            dbc[len(dbc)] = _zscore(resample(M))
    if len(dbc) < 3:
        return None, len(dbc)
    try:
        return analyse_data(dbc, TIMES), len(dbc)
    except Exception as e:
        print(f"    (rebuilt analyse failed for M{mouse}: {e})")
        return None, len(dbc)


def corr_block(rows, a, b, title):
    print(f"\n=== {title}  (n={len(rows)} mice) ===")
    print(f"{'metric':<26} {'Pearson r':>10} {'p':>7} {'Spearman':>9} {'p':>7}")
    for key, label in METRICS:
        xa = np.array([r[a][key] for r in rows], float)
        yb = np.array([r[b][key] for r in rows], float)
        ok = np.isfinite(xa) & np.isfinite(yb)
        xa, yb = xa[ok], yb[ok]
        if len(xa) >= 3:
            r_p, p_p = pearsonr(xa, yb)
            rho, p_s = spearmanr(xa, yb)
        else:
            r_p = p_p = rho = p_s = np.nan
        flag = "  *" if (np.isfinite(p_p) and p_p < 0.05) else ""
        print(f"{label:<26} {r_p:>10.2f} {p_p:>7.3f} {rho:>9.2f} {p_s:>7.3f}{flag}")


def scatter_figure(rows, arch):
    """Two rows (OLD .mat M1 vs NEW reach-windowed M1) x 5 metrics of arch-vs-M1."""
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    for col, (key, label) in enumerate(METRICS):
        for row, (m1key, tag) in enumerate([("m1_old", "OLD .mat M1"),
                                            ("m1_new", "NEW reach-win M1")]):
            ax = axes[row, col]
            xa = np.array([r[arch][key] for r in rows], float)
            yb = np.array([r[m1key][key] for r in rows], float)
            ok = np.isfinite(xa) & np.isfinite(yb)
            xa, yb = xa[ok], yb[ok]
            ids = [r["mouse"] for r, o in zip(rows, ok) if o]
            for xv, yv, mid in zip(xa, yb, ids):
                ax.scatter(xv, yv, s=55, color="#3182bd", zorder=3)
                ax.annotate(f"M{mid}", (xv, yv), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
            r_p = p_p = rho = p_s = np.nan
            if len(xa) >= 3:
                r_p, p_p = pearsonr(xa, yb)
                rho, p_s = spearmanr(xa, yb)
                sl, ic = np.polyfit(xa, yb, 1)
                xs = np.array([xa.min(), xa.max()])
                ax.plot(xs, sl * xs + ic,
                        color="crimson" if p_p < 0.05 else "#999999", lw=1.4, zorder=2)
            if row == 0:
                ax.set_title(label, fontsize=11)
            ax.set_xlabel(f"{arch.upper()} hidden", fontsize=8)
            ax.set_ylabel(f"{tag}", fontsize=8)
            ax.text(0.04, 0.92, f"r={r_p:.2f} p={p_p:.3f}\nρ={rho:.2f} p={p_s:.3f}",
                    transform=ax.transAxes, fontsize=8, va="top",
                    color="crimson" if (np.isfinite(p_p) and p_p < 0.05) else "black",
                    bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.8))
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(alpha=0.2, ls="--")
    fig.suptitle(f"{arch.upper()} hidden vs M1 rotational metrics — OLD .mat (top) vs "
                 f"reach-windowed M1 (bottom), n={len(rows)} mice", fontsize=14)
    plt.tight_layout()
    out = OUT / f"metric_corr_{arch}_m1_rebuilt.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out}")


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)
    print(f"Loaded RNN + MLP (input={in_sz}, output={out_sz})\n")

    print(f"{'mouse':<6} {'nrch':>5} | {'OLD M1':>16} | {'NEW M1 (reach-win)':>18}")
    print(f"{'':<6} {'':>5} | {'circ':>7} {'tangle':>8} | {'circ':>7} {'tangle':>8}")
    rows = []
    for m in sorted(by_mouse, key=int):
        gids = list(by_mouse[m].keys())
        # model metrics (unchanged)
        res = mouse_metrics(by_mouse[m], scaler, models)
        if res is None or res["rnn"] is None or res["mlp"] is None:
            print(f"M{m:<5} {len(gids):>5} | model metrics failed, skipped"); continue
        # old M1 from .mat
        mat = MAT_DIR / f"mouse_{m}_neural.mat"
        try:
            m1_old = analyse(mat) if mat.exists() else None
        except Exception:
            m1_old = None
        # new reach-windowed M1
        m1_new, n_used = m1_metrics_rebuilt(m, gids)
        if m1_old is None or m1_new is None:
            print(f"M{m:<5} {len(gids):>5} | M1 metrics unavailable "
                  f"(old={'ok' if m1_old else 'NA'}, new={'ok' if m1_new else 'NA'}), skipped")
            continue
        rows.append({"mouse": m, "rnn": res["rnn"], "mlp": res["mlp"],
                     "m1_old": m1_old, "m1_new": m1_new})
        print(f"M{m:<5} {n_used:>5} | {m1_old['circ']:>7.3f} {m1_old['tangling']:>8.2f} "
              f"| {m1_new['circ']:>7.3f} {m1_new['tangling']:>8.2f}")

    if len(rows) < 3:
        print("\nNot enough mice for correlation."); return

    # Are M1's own metrics consistent old vs new?
    print(f"\n--- M1 metric SHIFT (reach-windowing): mean over {len(rows)} mice ---")
    for key, label in METRICS:
        o = np.array([r["m1_old"][key] for r in rows], float)
        n = np.array([r["m1_new"][key] for r in rows], float)
        ok = np.isfinite(o) & np.isfinite(n)
        rr = pearsonr(o[ok], n[ok])[0] if ok.sum() >= 3 else np.nan
        print(f"  {label:<26} old={np.nanmean(o):6.3f}  new={np.nanmean(n):6.3f}  "
              f"(old↔new r={rr:.2f})")

    # The headline: model<->M1 correlations, OLD vs NEW M1
    corr_block(rows, "rnn", "m1_old", "RNN hidden  vs  OLD M1 (.mat)")
    corr_block(rows, "rnn", "m1_new", "RNN hidden  vs  NEW M1 (reach-windowed)")
    corr_block(rows, "mlp", "m1_old", "MLP hidden  vs  OLD M1 (.mat)")
    corr_block(rows, "mlp", "m1_new", "MLP hidden  vs  NEW M1 (reach-windowed)")

    scatter_figure(rows, "rnn")
    scatter_figure(rows, "mlp")


if __name__ == "__main__":
    main()
