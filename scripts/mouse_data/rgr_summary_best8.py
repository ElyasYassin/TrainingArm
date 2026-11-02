"""
rgr_summary_best8.py
====================
Summary of M1 rotational dynamics (RGR = R^2_skew / R^2_full) for all 16 mice,
computed on each mouse's 8 MOST-ROTATIONAL reaches (best-8 selection), matching
the original mouse_summary method.

Self-contained (jPCA logic inlined). Run in the myosuite env:
    cd scripts/mouse_data && python rgr_summary_best8.py
"""
from pathlib import Path

import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import jPCA
from jPCA.util import preprocess as _jpca_preprocess

DATA_DIR = Path("jpca_mouse_ephys")
OUT      = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)

NUM_JPCS = 4
N_BEST   = 8
TSTART   = -0.3
TEND     =  0.3


def _snap(val, times_list):
    return min(times_list, key=lambda t: abs(t - val))


def _plane_metrics(P, dt=1.0, eps=1e-12):
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[0] < 5:
        return None
    Pc = P - P.mean(axis=0, keepdims=True)
    evals = np.linalg.eigvalsh(np.cov(Pc.T))
    aspect = float(np.sqrt((evals[0] + eps) / (evals[-1] + eps)))
    theta = np.unwrap(np.arctan2(Pc[:, 1], Pc[:, 0]))
    omega = np.diff(theta) / dt
    if omega.size < 3:
        return None
    mean_omega = float(np.mean(np.abs(omega)))
    dominant = float(np.sign(np.median(omega))) or 1.0
    mono = float(np.mean(np.sign(omega) == dominant))
    sc = float(1.0 / (1.0 + np.std(omega) / (mean_omega + eps)))
    V = (Pc[2:] - Pc[:-2]) / (2.0 * dt)
    X = Pc[1:-1]
    valid = (np.linalg.norm(X, axis=1) > eps) & (np.linalg.norm(V, axis=1) > eps)
    if not np.any(valid):
        return None
    dot = np.sum(X[valid] * V[valid], axis=1)
    cross = X[valid, 0] * V[valid, 1] - X[valid, 1] * V[valid, 0]
    tang = float(np.mean(np.abs(np.sin(np.arctan2(cross, dot)))))
    return dict(aspect=aspect, monotonicity=mono, speed_consistency=sc,
                tangentiality=tang, mean_omega=mean_omega)


def _reach_rotation_score(traj, dt, eps=1e-12):
    if traj.shape[1] < 2:
        return 0.0
    m = _plane_metrics(traj[:, [0, 1]], dt=dt)
    if m is None:
        return 0.0
    return (m["aspect"] * m["monotonicity"] * m["tangentiality"]
            * m["speed_consistency"] * m["mean_omega"])


def _select_best_reaches(data_by_cond, times):
    keys = sorted(data_by_cond.keys())
    if len(keys) <= N_BEST:
        return keys
    D = next(iter(data_by_cond.values())).shape[1]
    num_jpcs = (min(NUM_JPCS, D, len(keys) - 1) // 2) * 2
    if num_jpcs < 2:
        return keys[:N_BEST]
    datasB = [data_by_cond[k] for k in keys]
    tl = list(times)
    ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    try:
        m = jPCA.JPCA(num_jpcs=num_jpcs)
        projected, _, _, _ = m.fit(datasB, times=tl, tstart=ts, tend=te)
    except Exception:
        return keys[:N_BEST]
    dt = float(np.mean(np.diff(np.asarray(times))))
    scores = [_reach_rotation_score(traj, dt) for traj in projected]
    top = np.argsort(scores)[-N_BEST:]
    return sorted([keys[i] for i in top])


def _compute_rgr(datasB, times, jpca_model, eps=1e-12):
    tl = list(times)
    ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    processed, _, _ = _jpca_preprocess(datasB, tl, tstart=ts, tend=te,
                                       pca=True, num_pcs=6, subtract_cc_mean=True)
    X = np.concatenate([x[:-1] for x in processed])
    X_dot = np.concatenate([np.diff(x, axis=0) for x in processed])
    M_lstq, _, _, _ = np.linalg.lstsq(X, X_dot, rcond=None)
    SS_tot = float(np.sum((X_dot - X_dot.mean(0, keepdims=True)) ** 2))
    if SS_tot < eps:
        return np.nan
    r2_skew = 1.0 - float(np.sum((X_dot - X @ jpca_model.M_skew.T) ** 2)) / SS_tot
    r2_full = 1.0 - float(np.sum((X_dot - X @ M_lstq) ** 2)) / SS_tot
    return float(r2_skew / r2_full) if abs(r2_full) > eps else np.nan


def load_mat(path):
    mat = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    Data = np.atleast_1d(mat["Data"].ravel())
    data_by_cond, times = {}, None
    for i, d in enumerate(Data):
        A = np.array(d.A, dtype=float)
        if A.ndim > 2:
            A = A.squeeze()
        data_by_cond[i] = A
        if times is None:
            times = np.array(d.times, dtype=float).ravel()
    return data_by_cond, times


def rgr_best8(path):
    data_by_cond, times = load_mat(path)
    n_total = len(data_by_cond)
    best = _select_best_reaches(data_by_cond, times)
    data_sel = {i: data_by_cond[k] for i, k in enumerate(best)}
    n_conds = len(data_sel)
    D = next(iter(data_sel.values())).shape[1]
    num_jpcs = (min(NUM_JPCS, D, n_conds - 1) // 2) * 2
    if num_jpcs < 2:
        return np.nan, n_conds, n_total
    datasB = [data_sel[i] for i in sorted(data_sel)]
    tl = list(times)
    ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    jpca_model = jPCA.JPCA(num_jpcs=num_jpcs)
    jpca_model.fit(datasB, times=tl, tstart=ts, tend=te)
    rgr = _compute_rgr(datasB, times, jpca_model)
    return rgr, n_conds, n_total


rows = []
for path in sorted(DATA_DIR.glob("mouse_*_neural.mat"),
                   key=lambda q: int(q.stem.split("_")[1])):
    mid = path.stem.split("_")[1]
    try:
        rgr, n_used, n_total = rgr_best8(path)
    except Exception as e:
        print(f"  M{mid}: FAILED ({e})")
        continue
    rows.append((mid, n_used, n_total, rgr))
    print(f"  M{mid}: best {n_used}/{n_total}  rgr={rgr:.3f}")

rows.sort(key=lambda r: r[3] if np.isfinite(r[3]) else -1, reverse=True)
mice = [f"M{m}" for m, _, _, _ in rows]
rgr  = np.array([v for _, _, _, v in rows])
ntot = [t for _, _, t, _ in rows]
x    = np.arange(len(rows))
mean = np.nanmean(rgr)

colors = ["#9ecae1" if t < 10 else "#3182bd" for t in ntot]
fig, ax = plt.subplots(figsize=(11, 5.5))
bars = ax.bar(x, rgr, color=colors, zorder=3)
ax.axhline(mean, color="crimson", ls="--", lw=1.4, label=f"mean = {mean:.2f}", zorder=4)
for b, t in zip(bars, ntot):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012,
            f"{t}r", ha="center", va="bottom", fontsize=7, color="#555")
ax.set_xticks(x); ax.set_xticklabels(mice, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("RGR  (R²_skew / R²_full)", fontsize=11)
ax.set_ylim(0, 1.0)
ax.set_title("Rotational dynamics of Real M1 — RGR per mouse  (best 8 reaches)\n"
             "light bars = <10 total reaches; 'Nr' = total reaches available",
             fontsize=12)
ax.legend(fontsize=9, frameon=False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.25, ls="--")
plt.tight_layout()
out = OUT / "rgr_summary_best8.png"
plt.savefig(out, dpi=160, bbox_inches="tight")
print(f"\nSaved {out}")
print(f"Mean RGR (best-8) = {mean:.3f}   range {np.nanmin(rgr):.3f}-{np.nanmax(rgr):.3f}")
