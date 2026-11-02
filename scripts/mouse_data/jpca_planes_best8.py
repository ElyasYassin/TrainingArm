"""
jpca_planes_best8.py
====================
jPCA plane-1 (jPC1 vs jPC2) trajectories for all 16 mice, fit on each mouse's
8 most-rotational reaches (best-8). One subplot per mouse, ordered by RGR.
Color = time within reach; dot = reach start; arrow = direction.

Self-contained. Run in the myosuite env:
    cd scripts/mouse_data && python jpca_planes_best8.py
"""
import math
from pathlib import Path

import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import jPCA
from jPCA.util import preprocess as _jpca_preprocess

DATA_DIR = Path("jpca_mouse_ephys")
OUT      = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)

NUM_JPCS = 4
N_BEST   = 8
TSTART   = -0.3
TEND     =  0.3


def _snap(val, tl):
    return min(tl, key=lambda t: abs(t - val))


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
    dom = float(np.sign(np.median(omega))) or 1.0
    mono = float(np.mean(np.sign(omega) == dom))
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


def _reach_score(traj, dt):
    if traj.shape[1] < 2:
        return 0.0
    m = _plane_metrics(traj[:, [0, 1]], dt=dt)
    return 0.0 if m is None else (m["aspect"] * m["monotonicity"] * m["tangentiality"]
                                  * m["speed_consistency"] * m["mean_omega"])


def _select_best(data_by_cond, times):
    keys = sorted(data_by_cond.keys())
    if len(keys) <= N_BEST:
        return keys
    D = next(iter(data_by_cond.values())).shape[1]
    nj = (min(NUM_JPCS, D, len(keys) - 1) // 2) * 2
    if nj < 2:
        return keys[:N_BEST]
    datasB = [data_by_cond[k] for k in keys]
    tl = list(times); ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    try:
        m = jPCA.JPCA(num_jpcs=nj)
        proj, _, _, _ = m.fit(datasB, times=tl, tstart=ts, tend=te)
    except Exception:
        return keys[:N_BEST]
    dt = float(np.mean(np.diff(np.asarray(times))))
    scores = [_reach_score(t, dt) for t in proj]
    return sorted([keys[i] for i in np.argsort(scores)[-N_BEST:]])


def _rgr(datasB, times, model, eps=1e-12):
    tl = list(times); ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    processed, _, _ = _jpca_preprocess(datasB, tl, tstart=ts, tend=te,
                                       pca=True, num_pcs=6, subtract_cc_mean=True)
    X = np.concatenate([x[:-1] for x in processed])
    Xd = np.concatenate([np.diff(x, axis=0) for x in processed])
    Ml, _, _, _ = np.linalg.lstsq(X, Xd, rcond=None)
    SS = float(np.sum((Xd - Xd.mean(0, keepdims=True)) ** 2))
    if SS < eps:
        return np.nan
    r2s = 1.0 - float(np.sum((Xd - X @ model.M_skew.T) ** 2)) / SS
    r2f = 1.0 - float(np.sum((Xd - X @ Ml) ** 2)) / SS
    return float(r2s / r2f) if abs(r2f) > eps else np.nan


def load_mat(path):
    mat = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    Data = np.atleast_1d(mat["Data"].ravel())
    dbc, times = {}, None
    for i, d in enumerate(Data):
        A = np.array(d.A, dtype=float)
        if A.ndim > 2:
            A = A.squeeze()
        dbc[i] = A
        if times is None:
            times = np.array(d.times, dtype=float).ravel()
    return dbc, times


def fit_mouse(path):
    dbc, times = load_mat(path)
    n_total = len(dbc)
    best = _select_best(dbc, times)
    sel = {i: dbc[k] for i, k in enumerate(best)}
    nj = (min(NUM_JPCS, next(iter(sel.values())).shape[1], len(sel) - 1) // 2) * 2
    if nj < 2:
        return None
    datasB = [sel[i] for i in sorted(sel)]
    tl = list(times); ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    model = jPCA.JPCA(num_jpcs=nj)
    projected, _, _, _ = model.fit(datasB, times=tl, tstart=ts, tend=te)
    return dict(projected=projected, rgr=_rgr(datasB, times, model),
                n_used=len(datasB), n_total=n_total)


def draw(ax, res, mid):
    proj = res["projected"]
    for traj in proj:
        if traj.shape[1] < 2:
            continue
        x, y = traj[:, 0], traj[:, 1]
        pts = np.stack([x, y], axis=1)
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(0, 1),
                            linewidth=1.5, alpha=0.85)
        lc.set_array(np.linspace(0, 1, len(x) - 1))
        ax.add_collection(lc)
        ax.plot(x[0], y[0], "o", color="black", ms=3, zorder=5)
        mid_i = len(x) // 2
        if 0 < mid_i < len(x):
            ax.annotate("", xy=(x[mid_i], y[mid_i]), xytext=(x[mid_i - 1], y[mid_i - 1]),
                        arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
    ax.axhline(0, color="gray", lw=0.4, alpha=0.5)
    ax.axvline(0, color="gray", lw=0.4, alpha=0.5)
    ax.autoscale(); ax.set_aspect("equal", "datalim")
    rgr_s = f"{res['rgr']:.2f}" if np.isfinite(res["rgr"]) else "nan"
    ax.set_title(f"M{mid}  RGR={rgr_s}  (best {res['n_used']}/{res['n_total']})",
                 fontsize=9)
    ax.set_xlabel("jPC1", fontsize=7); ax.set_ylabel("jPC2", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


results = []
for path in sorted(DATA_DIR.glob("mouse_*_neural.mat"),
                   key=lambda q: int(q.stem.split("_")[1])):
    mid = path.stem.split("_")[1]
    try:
        res = fit_mouse(path)
    except Exception as e:
        print(f"  M{mid}: FAILED ({e})")
        continue
    if res is None:
        continue
    results.append((mid, res))
    print(f"  M{mid}: RGR={res['rgr']:.3f}  ({res['n_used']}/{res['n_total']})")

# order by RGR descending (match the bar summary)
results.sort(key=lambda r: r[1]["rgr"] if np.isfinite(r[1]["rgr"]) else -1, reverse=True)

n = len(results)
ncols = 4
nrows = math.ceil(n / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 3.4))
axes_flat = np.array(axes).flatten()
for ax, (mid, res) in zip(axes_flat, results):
    draw(ax, res, mid)
for ax in axes_flat[n:]:
    ax.set_visible(False)

fig.suptitle("jPCA plane-1 (jPC1 vs jPC2) — Real M1 rotational dynamics, best-8 reaches\n"
             "color = time within reach (dark→bright);  dot = reach start",
             fontsize=12, y=1.0)
plt.tight_layout()
out = OUT / "jpca_planes_best8.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved {out}")
