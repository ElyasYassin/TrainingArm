"""
decode_kinematics.py
====================
Does M1 ENCODE the kinematics?  Cross-validated linear decoding of kinematics
from M1 population activity, per mouse, with a reach-shuffle permutation null.

For each mouse (has neural .mat + muscle sims):
  - match reaches (M1 .mat condition  <->  reach id  <->  kinematics .sto)
  - resample each reach's M1 (T, n_neurons) and kin (T, n_kin) to T=50
  - timepoints are samples; 5-fold CV SPLIT BY REACH (no within-reach leakage)
  - RidgeCV decode M1 -> kinematics; report variance-weighted R^2
  - null: shuffle the M1<->kin reach pairing, recompute CV R^2 (n_perm times)

Run in the myosuite env:
    cd scripts/mouse_data && python decode_kinematics.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io
from scipy.interpolate import interp1d
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_FIXED = 50
N_PERM = 200
N_COMP = 10                       # M1 PCA dims before ridge (fit on train only)
ALPHAS = [1, 10, 100, 1000, 10000]
MAT_DIR = Path("jpca_mouse_ephys")
SIM_DIR = Path("SimulationResults")
OUT = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

raw = json.load(open("df_reaches.json"))
_keys = list(raw["index"].keys())
df_rows = [{"mouse": int(raw["mouse"][k]), "index": int(raw["index"][k]),
            "beh": raw["behaviors"][k]} for k in _keys]
idx_to_mouse = {r["index"]: r["mouse"] for r in df_rows}


def load_mat(path):
    mat = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    Data = np.atleast_1d(mat["Data"].ravel())
    dbc = {}
    for i, d in enumerate(Data):
        A = np.array(d.A, dtype=float)
        if A.ndim > 2:
            A = A.squeeze()
        dbc[i] = A
    return dbc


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
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if len(arr) == T:
        return arr
    xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, T)
    return np.column_stack([interp1d(xo, arr[:, d])(xn) for d in range(arr.shape[1])])


def cv_r2(Xr, Yr, n_comp, n_splits):
    """5-fold CV by reach with per-fold PCA(n_comp) on M1; variance-weighted R^2."""
    n = len(Xr)
    kf = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=0)
    yt, yp = [], []
    for tr, te in kf.split(np.arange(n)):
        Xtr = np.vstack([Xr[i] for i in tr]); Ytr = np.vstack([Yr[i] for i in tr])
        Xte = np.vstack([Xr[i] for i in te]); Yte = np.vstack([Yr[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        nc = min(n_comp, Xtr.shape[1], Xtr.shape[0] - 1)
        pca = PCA(n_components=nc).fit(Xtr)
        Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
        m = RidgeCV(alphas=ALPHAS).fit(Ztr, Ytr)
        yp.append(m.predict(Zte)); yt.append(Yte)
    return r2_score(np.vstack(yt), np.vstack(yp), multioutput="variance_weighted")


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

results = []
for m in mice:
    dbc = load_mat(MAT_DIR / f"mouse_{m}_neural.mat")
    n_mat = len(dbc)
    succ = [r for r in df_rows if r["mouse"] == int(m) and r["beh"] == "success"]
    cond2gid = {i: succ[i]["index"] for i in range(len(succ))}
    shared = [(ci, gid) for ci, gid in cond2gid.items()
              if ci < n_mat and gid in kin_by_mouse[m]]
    if len(shared) < 5:
        print(f"  M{m}: only {len(shared)} shared reaches, skipping"); continue

    Xr = [resample(dbc[ci]) for ci, _ in shared]          # M1 (50, n_neur)
    Yr = [kin_by_mouse[m][gid] for _, gid in shared]      # kin (50, n_kin)
    n_neur = Xr[0].shape[1]

    obs = cv_r2(Xr, Yr, N_COMP, 5)
    null = np.array([cv_r2(Xr, [Yr[i] for i in rng.permutation(len(Yr))], N_COMP, 5)
                     for _ in range(N_PERM)])
    p = (1.0 + np.sum(null >= obs)) / (N_PERM + 1.0)
    results.append(dict(mouse=m, n=len(shared), n_neur=n_neur, r2=obs,
                        null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)),
                        p=p))
    print(f"  M{m}: reaches={len(shared)} neurons={n_neur} (PCA {N_COMP})  "
          f"decode R²={obs:.3f}  null={null.mean():.3f}  p={p:.4f}")

# ── plot ─────────────────────────────────────────────────────────────────────
results.sort(key=lambda r: r["r2"], reverse=True)
x = np.arange(len(results))
fig, ax = plt.subplots(figsize=(max(8, len(results) * 1.2), 5.5))
ax.bar(x, [r["r2"] for r in results], color="#3182bd", zorder=3, label="decode R² (CV)")
ax.scatter(x, [r["null_p95"] for r in results], color="black", marker="_", s=200,
           zorder=5, label="null 95th pct")
for xi, r in zip(x, results):
    if r["p"] < 0.05:
        ax.text(xi, max(r["r2"], r["null_p95"]) + 0.01, "*", ha="center", fontsize=14)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"M{r['mouse']}\n{r['n']}r/{r['n_neur']}n" for r in results], fontsize=8)
ax.set_ylabel("Decoding R²  (kinematics from M1, variance-weighted)", fontsize=10)
ax.set_title("Linear decoding of kinematics from M1 population activity\n"
             "5-fold CV split by reach;  black dash = reach-shuffle null 95th pct;  * p<0.05",
             fontsize=11)
ax.legend(fontsize=9, frameon=False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.25, ls="--")
plt.tight_layout()
out = OUT / "decode_kinematics.png"
plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"\nSaved {out}")

r2s = np.array([r["r2"] for r in results])
nsig = sum(1 for r in results if r["p"] < 0.05)
print(f"\nMean decode R² = {r2s.mean():.3f} ± {r2s.std()/np.sqrt(len(r2s)):.3f} (SEM)  "
      f"|  {nsig}/{len(results)} mice significant (p<0.05)")
