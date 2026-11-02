"""
corr_sweep.py
=============
Search for ANY M1-vs-kinematics correlation in the rotational metrics by sweeping
  - chunk size:   1, 2, 4, 8 reaches  (reach-matched)
  - mouse subset: all, best-3, worst-3  (ranked by per-mouse M1 circulation)
  - metric:       circulation, tangling (all chunk sizes);
                  R2_skew, antisymmetry, complex-eig (chunk >= 4 only)

Output: one heatmap of Pearson r (rows = metric x chunk, cols = subset) plus a
table and an honest multiple-comparisons tally.

Run in the myosuite env:
    cd scripts/mouse_data && python corr_sweep.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rotation_metrics import analyse_data, _circulation, _tangling, load_mat, OUT

CHUNKS = [1, 2, 4, 8]
T_FIXED = 50
MAT_DIR = Path("jpca_mouse_ephys")
SIM_DIR = Path("SimulationResults")
K = 3   # best-K / worst-K mice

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
    kk = [c for c in cols if "/value" in c or "/speed" in c]
    return np.column_stack([cm[k] for k in kk]) if kk else None


def resample(arr, T=T_FIXED):
    if len(arr) == T:
        return arr.astype(float)
    xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, T)
    return np.column_stack([interp1d(xo, arr[:, d])(xn) for d in range(arr.shape[1])])


def _zscore_pca(traj_list, k):
    A = np.concatenate(traj_list, 0).astype(float)
    mu, sd = A.mean(0, keepdims=True), A.std(0, keepdims=True) + 1e-8
    An = (A - mu) / sd
    kk = min(k, An.shape[1], An.shape[0] - 1)
    if kk < 2:
        return None
    _, _, Vt = np.linalg.svd(An, full_matrices=False)
    proj = An @ Vt[:kk].T
    lens = [t.shape[0] for t in traj_list]; ends = np.cumsum(lens); starts = np.concatenate([[0], ends[:-1]])
    return [proj[s:e] for s, e in zip(starts, ends)]


def geo_metrics(traj_list):
    """circulation + tangling via z-scored PCA plane (works for any chunk size)."""
    pc2 = _zscore_pca(traj_list, 2)
    circ = _circulation(pc2)[0] if pc2 is not None else np.nan
    pc6 = _zscore_pca(traj_list, 6)
    tang = _tangling(pc6, 0.02) if pc6 is not None else np.nan
    return {"circ": circ, "tangling": tang}


# ── kinematics per mouse ─────────────────────────────────────────────────────
kin_by_mouse = defaultdict(dict)
for sto in SIM_DIR.glob("*/muscle_solution_*.sto"):
    gid = int(sto.stem.split("_")[-1])
    if gid not in idx_to_mouse:
        continue
    k = parse_sto_kin(sto)
    if k is not None:
        kin_by_mouse[str(idx_to_mouse[gid])][gid] = resample(k)

mat_mice = {p.stem.split("_")[1] for p in MAT_DIR.glob("mouse_*_neural.mat")}
mice = sorted([m for m in kin_by_mouse if m in mat_mice], key=int)

# shared reach list per mouse (reach-matched M1 cond <-> kin gid)
shared_by_mouse, m1_data, m1_times = {}, {}, {}
for m in mice:
    dbc, times = load_mat(MAT_DIR / f"mouse_{m}_neural.mat")
    m1_data[m], m1_times[m] = dbc, times
    n_mat = len(dbc)
    succ = [r for r in df_rows if r["mouse"] == int(m) and r["beh"] == "success"]
    cond2gid = {i: succ[i]["index"] for i in range(len(succ))}
    shared_by_mouse[m] = [(ci, gid) for ci, gid in cond2gid.items()
                          if ci < n_mat and gid in kin_by_mouse[m]]

times_kin = np.linspace(-0.3, 0.3, T_FIXED)


def compute_chunks(c):
    """Return list of dicts {mouse, m1{...}, kin{...}} for chunk size c."""
    out = []
    for m in mice:
        shared = shared_by_mouse[m]
        for j in range(len(shared) // c):
            ch = shared[j * c:(j + 1) * c]
            m1_traj = [m1_data[m][ci] for ci, _ in ch]
            kin_traj = [kin_by_mouse[m][gid] for _, gid in ch]
            if c >= 4:
                try:
                    m1 = analyse_data({i: a for i, a in enumerate(m1_traj)}, m1_times[m])
                    kin = analyse_data({i: a for i, a in enumerate(kin_traj)}, times_kin)
                except Exception:
                    m1 = kin = None
                if m1 is None or kin is None:
                    continue
            else:
                m1, kin = geo_metrics(m1_traj), geo_metrics(kin_traj)
            out.append({"mouse": m, "m1": m1, "kin": kin})
    return out


data = {c: compute_chunks(c) for c in CHUNKS}
for c in CHUNKS:
    print(f"chunk={c}: {len(data[c])} chunks")

# rank mice by per-mouse mean M1 circulation at chunk=4
percirc = defaultdict(list)
for ch in data[4]:
    percirc[ch["mouse"]].append(ch["m1"]["circ"])
rank = sorted(mice, key=lambda m: np.nanmean(percirc[m]) if percirc[m] else -1, reverse=True)
best, worst = set(rank[:K]), set(rank[-K:])
print(f"\nRank by M1 circulation: {rank}")
print(f"best-{K}: {sorted(best, key=int)}   worst-{K}: {sorted(worst, key=int)}\n")

SUBSETS = [("all", set(mice)), (f"best{K}", best), (f"worst{K}", worst)]
ROWS = ([("circ", c) for c in CHUNKS] + [("tangling", c) for c in CHUNKS]
        + [("r2_skew", c) for c in (4, 8)] + [("antisym", c) for c in (4, 8)]
        + [("eigscore", c) for c in (4, 8)])
NAMES = {"circ": "Circulation", "tangling": "Tangling",
         "r2_skew": "R²_skew", "antisym": "Antisym", "eigscore": "Complex-eig"}

R = np.full((len(ROWS), len(SUBSETS)), np.nan)
P = np.full_like(R, np.nan)
N = np.zeros_like(R, dtype=int)
for i, (metric, c) in enumerate(ROWS):
    for j, (_, keep) in enumerate(SUBSETS):
        xs, ys = [], []
        for ch in data[c]:
            if ch["mouse"] not in keep:
                continue
            mv, kv = ch["m1"].get(metric, np.nan), ch["kin"].get(metric, np.nan)
            if np.isfinite(mv) and np.isfinite(kv):
                ys.append(mv); xs.append(kv)
        if len(xs) >= 4:
            r, p = pearsonr(xs, ys)
            R[i, j], P[i, j], N[i, j] = r, p, len(xs)

# ── heatmap ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.5, 9))
im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(SUBSETS))); ax.set_xticklabels([s[0] for s in SUBSETS])
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([f"{NAMES[m]}  c={c}" for m, c in ROWS], fontsize=9)
for i in range(len(ROWS)):
    for j in range(len(SUBSETS)):
        if np.isfinite(R[i, j]):
            star = "*" if P[i, j] < 0.05 else ""
            ax.text(j, i, f"{R[i, j]:.2f}{star}\nn={N[i, j]}", ha="center", va="center",
                    fontsize=7.5, color="black")
ax.set_title(f"M1 vs Kinematics — Pearson r sweep\nchunk size × mouse subset × metric  (* p<0.05)",
             fontsize=11)
plt.colorbar(im, ax=ax, label="Pearson r", fraction=0.046)
plt.tight_layout()
out = OUT / "corr_sweep.png"
plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"Saved {out}\n")

# ── honest multiple-comparisons tally ────────────────────────────────────────
finite = np.isfinite(P)
n_tests = int(finite.sum())
n_sig = int((P[finite] < 0.05).sum())
print(f"{'metric':<13}{'chunk':>6}{'subset':>9}{'r':>8}{'p':>9}{'n':>5}")
for i, (metric, c) in enumerate(ROWS):
    for j, (sname, _) in enumerate(SUBSETS):
        if np.isfinite(R[i, j]):
            sig = " *" if P[i, j] < 0.05 else ""
            print(f"{NAMES[metric]:<13}{c:>6}{sname:>9}{R[i, j]:>8.2f}{P[i, j]:>9.3f}{N[i, j]:>5}{sig}")
print(f"\nTotal tests: {n_tests}   significant at p<0.05: {n_sig}   "
      f"expected by chance: {0.05 * n_tests:.1f}")
print(f"Bonferroni threshold: p < {0.05 / max(n_tests,1):.4f}   "
      f"surviving: {int((P[finite] < 0.05/max(n_tests,1)).sum())}")
