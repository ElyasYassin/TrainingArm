"""
rotation_metrics_corr.py
========================
For each of the 5 rotation metrics, compute it on Real M1 and on KINEMATICS
(per mouse, best-8 reaches), then correlate M1 vs kinematics across the 8 sim
mice (Pearson + Spearman). One scatter panel per metric.

Kinematics = joint-angle (/value) + speed (/speed) channels from each reach's
muscle_solution_*.sto, resampled to T=50, with reaches as jPCA conditions.

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_metrics_corr.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rotation_metrics import analyse, analyse_data, OUT

T_FIXED = 50
MAT_DIR = Path("jpca_mouse_ephys")
SIM_DIR = Path("SimulationResults")

METRICS = [
    ("r2_skew",  "R²_skew"),
    ("antisym",  "Antisymmetry"),
    ("eigscore", "Complex-eig rotationality"),
    ("tangling", "Tangling (maxQ)"),
    ("circ",     "Plane circulation"),
]

# ── reach index -> mouse ─────────────────────────────────────────────────────
raw = json.load(open("df_reaches.json"))
idx_to_mouse = {int(raw["index"][k]): int(raw["mouse"][k]) for k in raw["index"]}


def parse_sto_kin(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    try:
        ei = next(i for i, l in enumerate(lines) if l.strip() == "endheader")
    except StopIteration:
        return None
    cols = lines[ei + 1].split("\t")
    rows = []
    for ln in lines[ei + 2:]:
        parts = ln.split("\t")
        if len(parts) == len(cols):
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                pass
    if len(rows) < 5:
        return None
    arr = np.array(rows, float)
    cm = {c: arr[:, i] for i, c in enumerate(cols)}
    kin_keys = [c for c in cols if "/value" in c or "/speed" in c]
    if not kin_keys:
        return None
    return np.column_stack([cm[k] for k in kin_keys])


def resample(arr, T=T_FIXED):
    if len(arr) == T:
        return arr.astype(float)
    xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, T)
    return np.column_stack([interp1d(xo, arr[:, d])(xn) for d in range(arr.shape[1])])


# ── gather kinematics per mouse ──────────────────────────────────────────────
kin_by_mouse = defaultdict(dict)
for sto in SIM_DIR.glob("*/muscle_solution_*.sto"):
    gid = int(sto.stem.split("_")[-1])
    if gid not in idx_to_mouse:
        continue
    kin = parse_sto_kin(sto)
    if kin is None:
        continue
    kin_by_mouse[str(idx_to_mouse[gid])][gid] = resample(kin)

mat_mice = {p.stem.split("_")[1] for p in MAT_DIR.glob("mouse_*_neural.mat")}
mice = sorted([m for m in kin_by_mouse if m in mat_mice], key=int)
print(f"Mice with kinematics + neural: {mice}")

times_kin = np.linspace(-0.3, 0.3, T_FIXED)

# ── compute M1 and kinematics metrics per mouse ──────────────────────────────
rows = []
for m in mice:
    m1 = analyse(MAT_DIR / f"mouse_{m}_neural.mat")
    dbc = {i: arr for i, (_, arr) in enumerate(sorted(kin_by_mouse[m].items()))}
    if len(dbc) < 3:
        print(f"  M{m}: only {len(dbc)} kin reaches, skipping"); continue
    kin = analyse_data(dbc, times_kin)
    if m1 is None or kin is None:
        print(f"  M{m}: analysis failed, skipping"); continue
    rows.append({"mouse": m, "m1": m1, "kin": kin})
    print(f"  M{m}: kin reaches={len(dbc)}")

print(f"\n{len(rows)} mice usable.\n")

# ── correlate per metric + scatter panels ────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
summary = []
for ax, (key, label) in zip(axes, METRICS):
    xk = np.array([r["kin"][key] for r in rows], float)
    ym = np.array([r["m1"][key] for r in rows], float)
    ok = np.isfinite(xk) & np.isfinite(ym)
    xk, ym, ids = xk[ok], ym[ok], [r["mouse"] for r, o in zip(rows, ok) if o]

    for xv, yv, mid in zip(xk, ym, ids):
        ax.scatter(xv, yv, s=55, color="#3182bd", zorder=3)
        ax.annotate(f"M{mid}", (xv, yv), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    r_p = p_p = rho = p_s = np.nan
    if len(xk) >= 3:
        r_p, p_p = pearsonr(xk, ym)
        rho, p_s = spearmanr(xk, ym)
        sl, ic = np.polyfit(xk, ym, 1)
        xs = np.array([xk.min(), xk.max()])
        ax.plot(xs, sl * xs + ic, color="crimson", lw=1.3, zorder=2)
    ax.set_title(f"{label}\nPearson r={r_p:.2f} (p={p_p:.3f})   "
                 f"Spearman ρ={rho:.2f} (p={p_s:.3f})", fontsize=10)
    ax.set_xlabel(f"Kinematics {label}", fontsize=9)
    ax.set_ylabel(f"M1 {label}", fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.2, ls="--")
    summary.append((label, len(xk), r_p, p_p, rho, p_s))

axes[-1].set_visible(False)
fig.suptitle(f"M1 vs Kinematics rotational metrics — per-mouse correlation "
             f"(n={len(rows)} sim mice, best-8)", fontsize=13)
plt.tight_layout()
out = OUT / "metric_corr_kinematics.png"
plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"Saved {out}\n")

print(f"{'metric':<26} {'n':>3} {'Pearson r':>10} {'p':>7} {'Spearman':>9} {'p':>7}")
for label, n, r_p, p_p, rho, p_s in summary:
    print(f"{label:<26} {n:>3} {r_p:>10.2f} {p_p:>7.3f} {rho:>9.2f} {p_s:>7.3f}")
