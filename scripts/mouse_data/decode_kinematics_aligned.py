"""
decode_kinematics_aligned.py
============================
Part (a) of the alignment fix: decode the REAL marker kinematics
(kinematics_{gid}.csv) from reach-windowed M1, with both signals co-registered
to the SAME physical reach interval.

Why this and not the .sto:
  decode_kinematics_rebuilt.py fixed the M1 window but still fed the OpenSim
  muscle_solution_*.sto kinematics, which live on a synthetic ~0.527 s grid whose
  mapping back to the real reach is ambiguous (89 samples for a 50-frame reach).
  That decode stayed at the null (1/8). Here we sidestep the .sto entirely:

    kinematics_{gid}.csv          real markers (paw/wrist/shoulder/elbow), clean clock
    start_time_kinematics_{gid}   reach onset within that clip (seconds)
    end_time_kinematics_{gid}     reach end   within that clip (seconds)

  The clip interval [start,end] is the SAME reach as df_reaches [reachInit,reachEnd],
  which maps to ephys seconds via the exact 150 fps key. So:
    M1   windowed to [reachInit_ephys, reachEnd_ephys]   (raw spikes -> rates)
    kin  trimmed to  [start_time, end_time]              (12 markers + finite-diff vel)
  -> both on the real reach interval, resampled to T=50, then CV-decoded.

Run in the myosuite env:
    cd scripts/mouse_data && python decode_kinematics_aligned.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FPS = 150.0
BIN = 0.010
SIG_BINS = 2
T_FIXED = 50
N_COMP = 10
N_PERM = 200
ALPHAS = [1, 10, 100, 1000, 10000]
MIN_REACH = 5

SIM_DIR = Path("SimulationResults")
MAT_DIR = Path("jpca_mouse_ephys")
OUT = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

# ---- df_reaches meta -------------------------------------------------------
raw = json.load(open("df_reaches.json"))
reach_meta = {}
for k in raw["index"]:
    gid = int(raw["index"][k])
    reach_meta[gid] = dict(
        mouse=int(raw["mouse"][k]), beh=raw["behaviors"][k],
        rInit=float(raw["reachInit"][k]), rMax=float(raw["reachMax"][k]),
        rEnd=float(raw["reachEnd"][k]), rMax_ephys=float(raw["reachMax_ephys"][k]),
    )

def reach_window_ephys(meta):
    em = meta["rMax_ephys"]
    return (em + (meta["rInit"] - meta["rMax"]) / FPS,
            em + (meta["rEnd"]  - meta["rMax"]) / FPS)

# ---- df_neural spikes by mouse ---------------------------------------------
print("Loading df_neural.json ...")
nj = json.load(open("df_neural.json"))
spikes_by_mouse = defaultdict(list)
for uk in nj["times"]:
    spikes_by_mouse[int(nj["mouse"][uk])].append(np.asarray(nj["times"][uk], float))
print(f"  {sum(len(v) for v in spikes_by_mouse.values())} units / {len(spikes_by_mouse)} mice")

def m1_reach(mouse, t0, t1):
    if not (t1 > t0):
        return None
    edges = np.arange(t0, t1 + BIN, BIN)
    if len(edges) < 6:
        return None
    units = spikes_by_mouse[mouse]
    M = np.empty((len(edges) - 1, len(units)))
    for j, sp in enumerate(units):
        c, _ = np.histogram(sp, bins=edges)
        M[:, j] = c / BIN
    return gaussian_filter1d(M, SIG_BINS, axis=0) if SIG_BINS > 0 else M

# ---- real marker kinematics, trimmed to the reach --------------------------
def _read1(p):
    try:
        return float(Path(p).read_text().strip().split(",")[0])
    except Exception:
        return None

real_kin = {}     # gid -> (T,24): 12 marker positions + 12 finite-diff velocities
for kcsv in SIM_DIR.glob("*/kinematics_*.csv"):
    gid = int(kcsv.stem.split("_")[-1])
    if gid not in reach_meta:
        continue
    st = kcsv.parent / f"start_time_kinematics_{gid}.csv"
    en = kcsv.parent / f"end_time_kinematics_{gid}.csv"
    if not (st.exists() and en.exists()):
        continue
    t0, t1 = _read1(st), _read1(en)
    if t0 is None or t1 is None or not (t1 > t0):
        continue
    try:
        df = pd.read_csv(kcsv)
    except Exception:
        continue
    if "time" not in df.columns:
        continue
    t = df["time"].values.astype(float)
    cols = [c for c in df.columns if c != "time"]
    Y = df[cols].values.astype(float)
    mask = (t >= t0) & (t <= t1)
    if mask.sum() < 5:
        continue
    pos = Y[mask]
    vel = np.gradient(pos, axis=0)
    real_kin[gid] = np.column_stack([pos, vel])

print(f"  real kinematics built for {len(real_kin)} reaches")

# ---- helpers ---------------------------------------------------------------
def resample(arr, T=T_FIXED):
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if len(arr) == T:
        return arr
    xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, T)
    return np.column_stack([interp1d(xo, arr[:, d])(xn) for d in range(arr.shape[1])])

def cv_r2(Xr, Yr, n_splits=5):
    n = len(Xr)
    kf = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=0)
    yt, yp = [], []
    for tr, te in kf.split(np.arange(n)):
        Xtr = np.vstack([Xr[i] for i in tr]); Ytr = np.vstack([Yr[i] for i in tr])
        Xte = np.vstack([Xr[i] for i in te]); Yte = np.vstack([Yr[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        nc = min(N_COMP, Xtr.shape[1], Xtr.shape[0] - 1)
        pca = PCA(n_components=nc).fit(Xtr)
        Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
        m = RidgeCV(alphas=ALPHAS).fit(Ztr, Ytr)
        yp.append(m.predict(Zte)); yt.append(Yte)
    return r2_score(np.vstack(yt), np.vstack(yp), multioutput="variance_weighted")

def build(m):
    Xr, Yr = [], []
    for gid, meta in reach_meta.items():
        if meta["mouse"] != m or meta["beh"] != "success" or gid not in real_kin:
            continue
        t0, t1 = reach_window_ephys(meta)
        M = m1_reach(m, t0, t1)
        if M is None:
            continue
        Xr.append(resample(M)); Yr.append(resample(real_kin[gid]))
    return Xr, Yr

# ---- run -------------------------------------------------------------------
mat_mice = sorted({int(p.stem.split("_")[1]) for p in MAT_DIR.glob("mouse_*_neural.mat")})
rows = []
print("\n########## REAL marker kinematics, reach-aligned M1 ##########")
for m in mat_mice:
    Xr, Yr = build(m)
    if len(Xr) < MIN_REACH:
        print(f"  M{m}: {len(Xr)} reaches, skipped"); continue
    obs = cv_r2(Xr, Yr)
    null = np.array([cv_r2(Xr, [Yr[i] for i in rng.permutation(len(Yr))]) for _ in range(N_PERM)])
    p = (1.0 + np.sum(null >= obs)) / (N_PERM + 1.0)
    rows.append(dict(mouse=m, n=len(Xr), n_neur=Xr[0].shape[1], r2=obs,
                     null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)), p=p))
    print(f"  M{m}: reaches={len(Xr)} neurons={Xr[0].shape[1]}  R2={obs:.3f}  "
          f"null={null.mean():.3f}  p={p:.4f}{'  *' if p < 0.05 else ''}")

if rows:
    r2s = np.array([r["r2"] for r in rows]); nsig = sum(r["p"] < 0.05 for r in rows)
    print(f"\n  >>> mean R2={r2s.mean():.3f} +/- {r2s.std()/np.sqrt(len(r2s)):.3f} SEM  "
          f"|  {nsig}/{len(rows)} mice significant")
    # plot
    rs = sorted(rows, key=lambda r: r["r2"], reverse=True); x = np.arange(len(rs))
    fig, ax = plt.subplots(figsize=(max(8, len(rs) * 1.2), 5.5))
    ax.bar(x, [r["r2"] for r in rs], color="#2ca02c", zorder=3, label="decode R² (CV)")
    ax.scatter(x, [r["null_p95"] for r in rs], color="black", marker="_", s=200, zorder=5, label="null 95th pct")
    for xi, r in zip(x, rs):
        if r["p"] < 0.05:
            ax.text(xi, max(r["r2"], r["null_p95"]) + 0.01, "*", ha="center", fontsize=14)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"M{r['mouse']}\n{r['n']}r/{r['n_neur']}n" for r in rs], fontsize=8)
    ax.set_ylabel("Decoding R² (variance-weighted)")
    ax.set_title("Reach-aligned M1 -> REAL marker kinematics decode\n"
                 "(M1 windowed to [reachInit,reachEnd]; kin trimmed to [start,end])", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout(); plt.savefig(OUT / "decode_kinematics_aligned.png", dpi=160, bbox_inches="tight")
    print(f"  saved {OUT / 'decode_kinematics_aligned.png'}")

    print("\n==== COMPARISON (OpenSim-pipeline mice) ====")
    print("  original .mat + .sto      : mean R²=0.058,  0/8 sig")
    print("  rebuilt M1 + .sto         : mean R²=0.045,  1/8 sig")
    print(f"  rebuilt M1 + REAL markers : mean R²={r2s.mean():.3f},  {nsig}/{len(rows)} sig")
