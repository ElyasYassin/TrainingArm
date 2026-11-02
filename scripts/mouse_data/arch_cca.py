"""
arch_cca.py
===========
Representational-similarity (SVCCA) among the three population signals:
    RNN hidden  ·  MLP hidden  ·  real M1
per mouse, as a complement to the scalar rotation-metric correlations
(arch_rotation_corr.py / arch_m1_corr.py).

Unlike those scripts -- which reduce each population to ONE rotation number per
mouse and correlate across 8 mice -- SVCCA compares the population activity
DIRECTLY: how much of one population's response subspace is linearly shared with
another's, within a single mouse.

Pairing
-------
RNN vs MLP : same reaches, same timesteps -> rows paired trivially (all reaches).
* vs M1    : M1 .mat condition i == i-th SUCCESS reach (success-reach order, the
             same matching used by rotation_metrics_corr_chunks.py). Model hidden
             states are extracted for those matched reaches. Each trajectory is
             resampled to T=50 over the reach window; matched conditions are
             stacked as (n_cond*50, units) for both views.

SVCCA (Raghu et al. 2017): center -> PCA-truncate each view to >=99% variance
(cap 20 comps) -> canonical correlations = singular values of Qx^T Qy where Qx,Qy
are orthonormal bases of the truncated views. Similarity = mean canonical corr.

Run in the myosuite env (after arch_train.py):
    cd scripts/mouse_data && python arch_cca.py
"""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, MAT_DIR, DEVICE
from arch_rotation_corr import load_models
from rotation_metrics import load_mat, OUT

HERE    = Path(__file__).parent
T_FIXED = 50
TSTART, TEND = -0.3, 0.3            # reach window (matches rotation_metrics)
VAR_KEEP, CAP = 0.99, 20           # SVCCA PCA truncation

PAIRS = [("rnn", "m1"), ("mlp", "m1"), ("rnn", "mlp")]
LABELS = {"rnn": "RNN", "mlp": "MLP", "m1": "M1"}


# ── df_reaches: success-reach order per mouse -> global reach id ──────────────
def success_reaches_by_mouse():
    raw = json.load(open(HERE / "df_reaches.json"))
    keys = list(raw["index"].keys())
    out = defaultdict(list)
    for k in keys:
        if raw["behaviors"][k] == "success":
            out[str(int(raw["mouse"][k]))].append(int(raw["index"][k]))
    return out


def resample(arr, T=T_FIXED):
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if len(arr) == T:
        return arr
    xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, T)
    return np.column_stack([interp1d(xo, arr[:, d])(xn) for d in range(arr.shape[1])])


def m1_window(traj, times):
    """Restrict an M1 condition trajectory to [TSTART, TEND], resample to T_FIXED."""
    times = np.asarray(times, float)
    mask = (times >= TSTART) & (times <= TEND)
    if mask.sum() < 5:
        mask = np.ones(len(times), bool)
    return resample(np.asarray(traj, float)[mask])


# ── SVCCA ────────────────────────────────────────────────────────────────────
def _pca_reduce(A, var=VAR_KEEP, cap=CAP):
    A = A - A.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(A, full_matrices=False)
    if S.sum() == 0:
        return U[:, :1]
    cum = np.cumsum(S ** 2) / np.sum(S ** 2)
    k = int(np.searchsorted(cum, var) + 1)
    k = max(1, min(k, cap, A.shape[1]))
    return U[:, :k] * S[:k]            # PCA scores (n, k)


def _reduce_qr(A):
    """PCA-truncate then orthonormalize -> Q basis of the retained subspace."""
    Q, _ = np.linalg.qr(_pca_reduce(A))
    return Q


def _canon_mean(Qx, Qy):
    s = np.clip(np.linalg.svd(Qx.T @ Qy, compute_uv=False), 0.0, 1.0)
    return float(s.mean())


def svcca(X, Y):
    """Mean SVCCA canonical correlation between two (n, *) matrices."""
    return _canon_mean(_reduce_qr(X), _reduce_qr(Y))


def svcca_with_null(X, Y, n_cond, T, n_perm=200, seed=0):
    """
    Observed SVCCA + a CONDITION-SHUFFLE null. Rows of X, Y must be in
    (cond, T) block order. The null permutes whole-trajectory condition blocks
    of Y against X, breaking reach-to-reach correspondence while preserving each
    view's marginal structure and the common reach-shape component. Computed at
    the same n/dimensionality, so it corrects the small-sample SVCCA inflation.

    Returns dict(obs, null_mean, null_p95, z, p).
    """
    Qx = _reduce_qr(X)                    # X fixed -> reduce once
    obs = _canon_mean(Qx, _reduce_qr(Y))
    Yc = Y.reshape(n_cond, T, -1)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        Ys = Yc[rng.permutation(n_cond)].reshape(n_cond * T, -1)
        null[i] = _canon_mean(Qx, _reduce_qr(Ys))
    z = (obs - null.mean()) / (null.std() + 1e-9)
    p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    return dict(obs=obs, null_mean=float(null.mean()),
                null_p95=float(np.percentile(null, 95)), z=float(z), p=float(p))


# ── per-mouse hidden-state extraction ────────────────────────────────────────
@torch.no_grad()
def hidden_for_reaches(reaches, gids, scaler, models):
    """Stack RNN & MLP hidden states (each resampled to T_FIXED) for given gids."""
    rnn_parts, mlp_parts = [], []
    for gid in gids:
        X = reaches[gid][0]
        xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
        rnn_parts.append(resample(models["rnn"].hidden_states(xt).cpu().numpy()))
        mlp_parts.append(resample(models["mlp"].hidden_states(xt).cpu().numpy()))
    return np.vstack(rnn_parts), np.vstack(mlp_parts)


def main():
    OUT.mkdir(exist_ok=True)
    mice_set = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice_set)
    succ = success_reaches_by_mouse()

    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)
    print(f"Loaded RNN + MLP (input={in_sz}, output={out_sz})\n")

    results = {p: {} for p in PAIRS}            # pair -> {mouse: dict(obs,null_mean,...)}

    for m in sorted(by_mouse, key=int):
        reaches = by_mouse[m]

        # --- RNN vs MLP: ALL reaches of this mouse (paired rows) -------------
        all_gids = sorted(reaches)
        rnn_all, mlp_all = hidden_for_reaches(reaches, all_gids, scaler, models)
        results[("rnn", "mlp")][m] = svcca_with_null(
            rnn_all, mlp_all, len(all_gids), T_FIXED)

        # --- model vs M1: reach-matched success conditions ------------------
        dbc, times_neural = load_mat(MAT_DIR / f"mouse_{m}_neural.mat")
        n_mat = len(dbc)
        matched = [(ci, gid) for ci, gid in enumerate(succ.get(m, []))
                   if ci < n_mat and gid in reaches]
        if len(matched) >= 3:
            m1_stack = np.vstack([m1_window(dbc[ci], times_neural) for ci, _ in matched])
            gids_m = [gid for _, gid in matched]
            rnn_m, mlp_m = hidden_for_reaches(reaches, gids_m, scaler, models)
            for arch, hid in (("rnn", rnn_m), ("mlp", mlp_m)):
                results[(arch, "m1")][m] = svcca_with_null(
                    hid, m1_stack, len(matched), T_FIXED)
            r = {p: results[p][m] for p in PAIRS}
            print(f"  M{m}: {len(all_gids)} reaches, {len(matched)} M1-matched  | "
                  f"RNN-MLP={r[('rnn','mlp')]['obs']:.3f}(null{r[('rnn','mlp')]['null_mean']:.3f})  "
                  f"RNN-M1={r[('rnn','m1')]['obs']:.3f}(null{r[('rnn','m1')]['null_mean']:.3f})  "
                  f"MLP-M1={r[('mlp','m1')]['obs']:.3f}(null{r[('mlp','m1')]['null_mean']:.3f})")
        else:
            print(f"  M{m}: {len(all_gids)} reaches, only {len(matched)} M1-matched "
                  f"-> M1 pairs skipped | RNN-MLP={results[('rnn','mlp')][m]['obs']:.3f}")

    # ── summary table: observed, null, above-null (obs-null), z, p ────────────
    mice = sorted(by_mouse, key=int)
    for a, b in PAIRS:
        d = results[(a, b)]
        print(f"\n=== {LABELS[a]}–{LABELS[b]}  (SVCCA vs condition-shuffle null) ===")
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
    colors = {("rnn", "m1"): "#1f77b4", ("mlp", "m1"): "#ff7f0e", ("rnn", "mlp"): "#2ca02c"}
    for j, p in enumerate(PAIRS):
        obs = [results[p].get(m, {}).get("obs", np.nan) for m in mice]
        p95 = [results[p].get(m, {}).get("null_p95", np.nan) for m in mice]
        xpos = x + (j - 1) * w
        ax.bar(xpos, obs, w, label=f"{LABELS[p[0]]}–{LABELS[p[1]]}", color=colors[p], zorder=3)
        # null 95th-pct marker per bar (black cap = chance ceiling)
        ax.scatter(xpos, p95, marker="_", s=120, color="black", linewidths=1.6,
                   zorder=5, label="null 95th pct" if j == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("SVCCA mean canonical correlation")
    ax.set_title("Representational similarity (SVCCA) vs condition-shuffle null\n"
                 "bars = observed · black caps = null 95th pct (above cap ⇒ above chance)",
                 fontsize=12)
    ax.legend(frameon=False, ncol=2); ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout()
    out = OUT / "cca_rnn_mlp_m1_null.png"
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
