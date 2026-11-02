"""
rotation_metrics_corr_chunks.py
===============================
M1-vs-kinematics correlation for each of the 5 rotation metrics, with
REACH-MATCHED CHUNKS OF 4 as the data points (instead of one point per mouse).

For each mouse: map M1 .mat conditions -> global reach id (success-reach order),
intersect with reaches that have kinematics, partition the shared reaches into
non-overlapping groups of 4, and compute every metric on that chunk for BOTH M1
and kinematics (same 4 reaches). Correlate pooled across all chunks.

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_metrics_corr_chunks.py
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

from rotation_metrics import analyse_data, load_mat, OUT

CHUNK = 4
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

# ── df_reaches rows in order ─────────────────────────────────────────────────
raw = json.load(open("df_reaches.json"))
_keys = list(raw["index"].keys())
df_rows = [{"mouse": int(raw["mouse"][k]), "index": int(raw["index"][k]),
            "beh": raw["behaviors"][k]} for k in _keys]
idx_to_mouse = {r["index"]: r["mouse"] for r in df_rows}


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


# ── kinematics per mouse, keyed by global reach id ───────────────────────────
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

times_kin = np.linspace(-0.3, 0.3, T_FIXED)

# ── build reach-matched chunks of 4 and compute metrics ──────────────────────
chunk_rows = []
for m in mice:
    dbc, times_neural = load_mat(MAT_DIR / f"mouse_{m}_neural.mat")
    n_mat = len(dbc)
    success = [r for r in df_rows if r["mouse"] == int(m) and r["beh"] == "success"]
    mat_cond_to_gid = {i: success[i]["index"] for i in range(len(success))}
    shared = [(ci, gid) for ci, gid in mat_cond_to_gid.items()
              if ci < n_mat and gid in kin_by_mouse[m]]
    n_chunks = len(shared) // CHUNK
    made = 0
    for c in range(n_chunks):
        chunk = shared[c * CHUNK:(c + 1) * CHUNK]
        m1d = {i: dbc[ci] for i, (ci, _) in enumerate(chunk)}
        kd = {i: kin_by_mouse[m][gid] for i, (_, gid) in enumerate(chunk)}
        try:
            m1 = analyse_data(m1d, times_neural)
            kin = analyse_data(kd, times_kin)
        except Exception:
            continue
        if m1 is None or kin is None:
            continue
        chunk_rows.append({"mouse": m, "m1": m1, "kin": kin})
        made += 1
    print(f"  M{m}: {len(shared)} shared reaches -> {made} chunks of {CHUNK}")

print(f"\nTotal chunks: {len(chunk_rows)}\n")

# ── correlate per metric ─────────────────────────────────────────────────────
umice = sorted({r["mouse"] for r in chunk_rows}, key=int)
cmap = plt.cm.tab10
mcol = {m: cmap(i % 10) for i, m in enumerate(umice)}

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
summary = []
for ax, (key, label) in zip(axes, METRICS):
    xk = np.array([r["kin"][key] for r in chunk_rows], float)
    ym = np.array([r["m1"][key] for r in chunk_rows], float)
    cols = [mcol[r["mouse"]] for r in chunk_rows]
    ok = np.isfinite(xk) & np.isfinite(ym)
    xk, ym = xk[ok], ym[ok]
    cols = [c for c, o in zip(cols, ok) if o]
    ax.scatter(xk, ym, c=cols, s=28, alpha=0.8, zorder=3)
    r_p, p_p = pearsonr(xk, ym)
    rho, p_s = spearmanr(xk, ym)
    sl, ic = np.polyfit(xk, ym, 1)
    xs = np.array([xk.min(), xk.max()])
    ax.plot(xs, sl * xs + ic, color="crimson", lw=1.4, zorder=4)
    ax.set_title(f"{label}\nPearson r={r_p:.2f} (p={p_p:.3g})   "
                 f"Spearman ρ={rho:.2f} (p={p_s:.3g})   n={len(xk)}", fontsize=9.5)
    ax.set_xlabel(f"Kinematics {label}", fontsize=9)
    ax.set_ylabel(f"M1 {label}", fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.2, ls="--")
    summary.append((label, len(xk), r_p, p_p, rho, p_s))

# legend in 6th panel
lax = axes[-1]; lax.axis("off")
handles = [plt.Line2D([], [], marker="o", ls="", color=mcol[m], label=f"M{m}") for m in umice]
lax.legend(handles=handles, title="mouse (chunk color)", loc="center", ncol=2, frameon=False)

fig.suptitle(f"M1 vs Kinematics rotational metrics — reach-matched chunks of {CHUNK} "
             f"(n={len(chunk_rows)} chunks, {len(umice)} mice)", fontsize=13)
plt.tight_layout()
out = OUT / "metric_corr_kinematics_chunks.png"
plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"Saved {out}\n")

print(f"{'metric':<26} {'n':>4} {'Pearson r':>10} {'p':>9} {'Spearman':>9} {'p':>9}")
for label, n, r_p, p_p, rho, p_s in summary:
    print(f"{label:<26} {n:>4} {r_p:>10.2f} {p_p:>9.4f} {rho:>9.2f} {p_s:>9.4f}")
