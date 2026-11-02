"""
arch_cca_kin.py
===============
SVCCA (with condition-shuffle null) of each population signal against the mouse
reach KINEMATICS -- the signal that feeds the decoders and is the M1 mice's own
behavior. Complements arch_cca.py (which compared RNN/MLP/M1 to each other).

Three pairs, per mouse:
  RNN hidden ↔ kinematics   (positive control: hidden built from kinematics)
  MLP hidden ↔ kinematics   (positive control)
  M1         ↔ kinematics   (does the brain encode reach kinematics?)

Kinematics = the full 18-dim model input (joint angles + speeds + hand + elbow),
per reach, resampled to T=50. M1 uses reach-matched success conditions (same
matching as arch_cca.py). SVCCA is invariant to the input StandardScaler, so raw
vs scaled kinematics give identical canonical correlations.

Run in the myosuite env (after arch_train.py):
    cd scripts/mouse_data && python arch_cca_kin.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, MAT_DIR
from arch_rotation_corr import load_models
from arch_cca import (
    HERE, T_FIXED, resample, m1_window, svcca_with_null,
    hidden_for_reaches, success_reaches_by_mouse,
)
from rotation_metrics import load_mat, OUT

PAIRS  = ["rnn", "mlp", "m1"]                  # each vs kinematics
LABELS = {"rnn": "RNN hidden", "mlp": "MLP hidden", "m1": "M1"}
COLORS = {"rnn": "#1f77b4", "mlp": "#ff7f0e", "m1": "#d62728"}


def kin_stack(reaches, gids):
    """Stack resampled kinematics (kin = reaches[gid][2]) for given gids."""
    return np.vstack([resample(reaches[gid][2]) for gid in gids])


def main():
    OUT.mkdir(exist_ok=True)
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    succ = success_reaches_by_mouse()

    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)
    print(f"Loaded RNN + MLP (input={in_sz}, output={out_sz})\n")

    results = {p: {} for p in PAIRS}           # signal -> {mouse: null dict}

    for m in sorted(by_mouse, key=int):
        reaches = by_mouse[m]

        # RNN/MLP vs kinematics: ALL reaches (paired rows) -------------------
        all_gids = sorted(reaches)
        rnn_all, mlp_all = hidden_for_reaches(reaches, all_gids, scaler, models)
        kin_all = kin_stack(reaches, all_gids)
        results["rnn"][m] = svcca_with_null(rnn_all, kin_all, len(all_gids), T_FIXED)
        results["mlp"][m] = svcca_with_null(mlp_all, kin_all, len(all_gids), T_FIXED)

        # M1 vs kinematics: reach-matched success conditions -----------------
        dbc, times_neural = load_mat(MAT_DIR / f"mouse_{m}_neural.mat")
        n_mat = len(dbc)
        matched = [(ci, gid) for ci, gid in enumerate(succ.get(m, []))
                   if ci < n_mat and gid in reaches]
        if len(matched) >= 3:
            m1_stack = np.vstack([m1_window(dbc[ci], times_neural) for ci, _ in matched])
            kin_m = kin_stack(reaches, [gid for _, gid in matched])
            results["m1"][m] = svcca_with_null(m1_stack, kin_m, len(matched), T_FIXED)
            r = {p: results[p][m] for p in PAIRS}
            print(f"  M{m}: {len(all_gids)} reaches, {len(matched)} M1-matched  | "
                  f"RNN-kin={r['rnn']['obs']:.3f}(null{r['rnn']['null_mean']:.3f})  "
                  f"MLP-kin={r['mlp']['obs']:.3f}(null{r['mlp']['null_mean']:.3f})  "
                  f"M1-kin={r['m1']['obs']:.3f}(null{r['m1']['null_mean']:.3f})")
        else:
            print(f"  M{m}: {len(all_gids)} reaches, only {len(matched)} M1-matched "
                  f"-> M1 skipped")

    # ── summary tables ────────────────────────────────────────────────────────
    mice = sorted(by_mouse, key=int)
    for p in PAIRS:
        d = results[p]
        print(f"\n=== {LABELS[p]} vs kinematics  (SVCCA vs condition-shuffle null) ===")
        print(f"{'mouse':<6} {'obs':>7} {'null':>7} {'obs-null':>9} {'z':>7} {'p':>7}")
        for m in mice:
            r = d.get(m)
            if r is None:
                print(f"{('M'+m):<6} {'--':>7}"); continue
            print(f"{('M'+m):<6} {r['obs']:7.3f} {r['null_mean']:7.3f} "
                  f"{r['obs']-r['null_mean']:9.3f} {r['z']:7.2f} {r['p']:7.3f}")
        vals = [d[m] for m in mice if m in d]
        mo = np.mean([v['obs'] for v in vals]); mn = np.mean([v['null_mean'] for v in vals])
        mz = np.mean([v['z'] for v in vals])
        print(f"{'mean':<6} {mo:7.3f} {mn:7.3f} {mo-mn:9.3f} {mz:7.2f}")

    # ── bar chart: observed bars with null 95th-pct caps ──────────────────────
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(mice)); w = 0.26
    for j, p in enumerate(PAIRS):
        obs = [results[p].get(m, {}).get("obs", np.nan) for m in mice]
        p95 = [results[p].get(m, {}).get("null_p95", np.nan) for m in mice]
        xpos = x + (j - 1) * w
        ax.bar(xpos, obs, w, label=f"{LABELS[p]}", color=COLORS[p], zorder=3)
        ax.scatter(xpos, p95, marker="_", s=120, color="black", linewidths=1.6,
                   zorder=5, label="null 95th pct" if j == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("SVCCA mean canonical correlation")
    ax.set_title("Population ↔ reach kinematics (SVCCA vs condition-shuffle null)\n"
                 "bars = observed · black caps = null 95th pct (above cap ⇒ above chance)",
                 fontsize=12)
    ax.legend(frameon=False, ncol=2); ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout()
    out = OUT / "cca_vs_kinematics_null.png"
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
