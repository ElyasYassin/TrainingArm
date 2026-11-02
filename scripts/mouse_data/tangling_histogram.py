"""
tangling_histogram.py
=====================
Distribution of per-timepoint tangling Q(t) for one mouse (default M271),
M1 vs RNN vs MLP -- the thing the single stored `tangling` number is the max of.

rotation_metrics._tangling returns q.max(axis=1).max(); this recomputes the same
q with the same preprocessing (best-8 selection, jPCA preprocess, num_pcs=6,
identical dt) and keeps the whole q.max(axis=1) vector instead of collapsing it.

Two panels:
    A  Q(t) for M1 / RNN / MLP, model window -- the valid three-way comparison
    B  Q(t) for M1 only, true-reach window vs model window -- the artifact

Outputs (figures_mouse_ephys/):
    report_tangling_hist_M<mouse>.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python tangling_histogram.py [mouse]
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))

import rotation_metrics as RM                                    # noqa: E402
from rotation_metrics import _jpca_preprocess, _select_best, _snap  # noqa: E402
from arch_rotation_corr import TIMES                             # noqa: E402
from reach_quality import keep_gids                              # noqa: E402

MOUSE = sys.argv[1] if len(sys.argv) > 1 else "271"
VARIANT = "keep"          # good reaches (v2)
SYSTEMS = [("m1_new", "M1", "#444444"), ("rnn", "RNN", "#1f77b4"),
           ("mlp", "MLP", "#ff7f0e")]
ALPHA = 0.1


def q_pointwise(dbc, times, num_pcs=6):
    """Per-timepoint tangling Q(t): _tangling's q.max(axis=1), uncollapsed."""
    best = _select_best(dbc, times)
    sel = [dbc[k] for k in best]
    D = sel[0].shape[1]
    if (min(RM.NUM_JPCS, D, len(sel) - 1) // 2) * 2 < 2:
        return None
    tl = list(times)
    ts, te = _snap(RM.TSTART, tl), _snap(RM.TEND, tl)
    processed, _, _ = _jpca_preprocess(sel, tl, tstart=ts, tend=te, pca=True,
                                       num_pcs=min(num_pcs, D),
                                       subtract_cc_mean=True)
    win = np.asarray(tl); win = win[(win >= ts) & (win <= te)]
    dt = float(np.mean(np.diff(win))) if len(win) >= 2 else 0.02

    A = np.concatenate(processed, 0).astype(float)
    ends = np.cumsum([t.shape[0] for t in processed])
    starts = np.concatenate([[0], ends[:-1]])
    X = A - A.mean(0, keepdims=True)
    Xd = np.zeros_like(X)
    for s, e in zip(starts, ends):
        d = np.diff(X[s:e], axis=0)
        Xd[s:e] = np.vstack([d[[0]], d])
    Xd /= dt
    const = ALPHA * float(np.sum(np.var(X, axis=0)))
    ds = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    dd = np.sum((Xd[:, None, :] - Xd[None, :, :]) ** 2, axis=-1)
    q = dd / (ds + const)
    np.fill_diagonal(q, 0.0)
    return q.max(axis=1)


def load(name):
    return pickle.load(open(HERE / name, "rb"))


def series(traj, sysk):
    gids = [g for g in traj[MOUSE] if VARIANT != "keep" or g in KEEP]
    dbc = {i: traj[MOUSE][g][sysk] for i, g in enumerate(gids)}
    return q_pointwise(dbc, TIMES), len(gids)


KEEP = set(keep_gids())
aligned = load("traj_by_mouse_aligned.pkl")
true_w = load("traj_by_mouse.pkl")

if MOUSE not in aligned:
    raise SystemExit(f"mouse {MOUSE} not in traj_by_mouse_aligned.pkl")

qs = {}
for sysk, lab, _ in SYSTEMS:
    q, n = series(aligned, sysk)
    qs[lab] = q
q_true_m1, n_reach = series(true_w, "m1_new")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
fig.suptitle(f"Per-timepoint tangling Q(t) — M{MOUSE}, good reaches "
             f"(n={n_reach} reaches, best-8 pool, 6 PCs)", fontsize=12.5, y=1.02)

# ---- A: three systems, model window ---------------------------------------
ax = axes[0]
lo = min(np.min(v[v > 0]) for v in qs.values())
hi = max(v.max() for v in qs.values())
bins = np.logspace(np.log10(lo), np.log10(hi * 1.05), 40)
for (sysk, lab, col) in SYSTEMS:
    v = qs[lab]
    ax.hist(v, bins=bins, alpha=.55, color=col, label=
            f"{lab}   median {np.median(v):,.0f}   max {v.max():,.0f}",
            edgecolor="white", linewidth=.4)
    ax.axvline(np.median(v), color=col, ls="--", lw=1.6)
ax.set_xscale("log")
ax.set_xlabel("Q(t)  (log)")
ax.set_ylabel("timepoints")
ax.set_title("A  Model window — the valid three-way comparison\n"
             "dashed = median; the stored 'tangling' is the right-hand tail max",
             fontsize=10.5, loc="left")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(alpha=.3)

# ---- B: M1 in both windows -------------------------------------------------
ax = axes[1]
pair = [("true reach [reachInit, reachEnd]", q_true_m1, "#b03030"),
        ("model window [onset, onset+1/3 s]", qs["M1"], "#444444")]
lo = min(np.min(v[v > 0]) for _, v, _ in pair)
hi = max(v.max() for _, v, _ in pair)
bins = np.logspace(np.log10(lo), np.log10(hi * 1.05), 40)
for lab, v, col in pair:
    ax.hist(v, bins=bins, alpha=.55, color=col, edgecolor="white", linewidth=.4,
            label=f"{lab}\n   median {np.median(v):,.0f}   max {v.max():,.0f}")
    ax.axvline(np.median(v), color=col, ls="--", lw=1.6)
ax.set_xscale("log")
ax.set_xlabel("Q(t)  (log)")
ax.set_ylabel("timepoints")
ax.set_title("B  M1 only, both windows — the duration artifact\n"
             "same spikes, same reaches; only the window differs",
             fontsize=10.5, loc="left")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(alpha=.3)

fig.tight_layout()
for ext in ("png", "svg"):
    p = OUT / f"report_tangling_hist_M{MOUSE}.{ext}"
    fig.savefig(p, dpi=170 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print(f"\nM{MOUSE}, good reaches — Q(t) distribution")
print(f"  {'series':34s}{'n':>6}{'median':>11}{'p90':>11}{'max':>13}")
rows = [("M1  (model window)", qs["M1"]), ("RNN (model window)", qs["RNN"]),
        ("MLP (model window)", qs["MLP"]), ("M1  (true-reach window)", q_true_m1)]
for lab, v in rows:
    print(f"  {lab:34s}{v.size:6d}{np.median(v):11,.0f}"
          f"{np.percentile(v, 90):11,.0f}{v.max():13,.0f}")
print(f"\n  median ratios (model window): RNN/M1 = "
      f"{np.median(qs['RNN'])/np.median(qs['M1']):.1f}x, "
      f"MLP/M1 = {np.median(qs['MLP'])/np.median(qs['M1']):.1f}x")
