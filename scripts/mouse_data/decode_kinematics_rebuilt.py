"""
decode_kinematics_rebuilt.py
============================
Decisive test of whether the M1<->kinematics null is a raster-ALIGNMENT artifact.

The pre-built jpca_mouse_ephys/mouse_*_neural.mat rasters are a fixed +/-1 s
(2.0 s) window centred on reachMax, binned at 40 ms, while the OpenSim
kinematics span only the ~0.26 s reach anchored at reach ONSET. Resampling both
to T=50 pairs temporally mismatched samples -> decode goes to the shuffle null
(see decode_kinematics.py: mean R^2=0.058, 0/8 mice significant).

Here we REBUILD M1 directly from raw spikes (df_neural.json), windowed to each
reach's OWN interval in ephys time, and re-run the decode. Frame->ephys is exact
(150.00 fps, R^2=1.0 every mouse), so each reach's [reachInit, reachEnd] frames
map to ephys seconds with sub-ms precision.

Two decode targets:
  A) OpenSim kinematics (muscle_solution_*.sto /value+/speed) -- SAME target as
     the failing decode_kinematics.py, so the ONLY change is M1 windowing
     (controlled comparison). M1 windowed to [reachInit, reachEnd].
  B) Paw trajectory (df_reaches xpos_toEnd/ypos_toEnd, reachMax->reachEnd) --
     real behaviour on the SAME 150 fps clock as the spikes, so alignment is
     guaranteed (removes the synthetic 0.527 s .sto grid as a confound).
     M1 windowed to [reachMax, reachEnd].

Per mouse: 5-fold CV by reach, PCA(10) on M1 (train only), RidgeCV decode,
variance-weighted R^2, vs a reach-shuffle permutation null.

Run in the myosuite env:
    cd scripts/mouse_data && python decode_kinematics_rebuilt.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- config ----------------------------------------------------------------
FPS      = 150.0          # exact frame->ephys rate (R^2=1.0 all mice)
BIN      = 0.010          # 10 ms spike bins
SIG_BINS = 2              # Gaussian smoothing sigma (in bins) -> ~20 ms
T_FIXED  = 50
N_COMP   = 10
N_PERM   = 200
ALPHAS   = [1, 10, 100, 1000, 10000]
MIN_REACH = 5

SIM_DIR = Path("SimulationResults")
MAT_DIR = Path("jpca_mouse_ephys")        # only used to pick the same 8 mice
OUT     = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


# ---- df_reaches ------------------------------------------------------------
raw = json.load(open("df_reaches.json"))
_keys = list(raw["index"].keys())
reach_meta = {}     # gid -> dict
for k in _keys:
    gid = int(raw["index"][k])
    reach_meta[gid] = dict(
        mouse=int(raw["mouse"][k]),
        beh=raw["behaviors"][k],
        rInit=float(raw["reachInit"][k]),
        rMax=float(raw["reachMax"][k]),
        rEnd=float(raw["reachEnd"][k]),
        rMax_ephys=float(raw["reachMax_ephys"][k]),
        xpos=np.asarray(raw["xpos_toEnd"][k], float),
        ypos=np.asarray(raw["ypos_toEnd"][k], float),
    )


def reach_window_ephys(meta, anchor="init"):
    """Return (t0, t1) ephys seconds for a reach, frames->seconds at FPS."""
    em = meta["rMax_ephys"]
    if anchor == "init":
        t0 = em + (meta["rInit"] - meta["rMax"]) / FPS
        t1 = em + (meta["rEnd"]  - meta["rMax"]) / FPS
    else:  # reachMax -> reachEnd  (for the paw target)
        t0 = em
        t1 = em + (meta["rEnd"] - meta["rMax"]) / FPS
    return t0, t1


# ---- df_neural: spikes grouped by mouse ------------------------------------
print("Loading df_neural.json ...")
nj = json.load(open("df_neural.json"))
spikes_by_mouse = defaultdict(list)        # mouse(int) -> list[np.array spiketimes]
for uk in nj["times"]:
    m = int(nj["mouse"][uk])
    spikes_by_mouse[m].append(np.asarray(nj["times"][uk], float))
print(f"  {sum(len(v) for v in spikes_by_mouse.values())} units across "
      f"{len(spikes_by_mouse)} mice")


# ---- M1 firing-rate matrix for one reach window ----------------------------
def m1_reach(mouse, t0, t1):
    """(T, n_neurons) smoothed firing rate for [t0,t1], or None."""
    if not (t1 > t0):
        return None
    edges = np.arange(t0, t1 + BIN, BIN)
    if len(edges) < 6:                      # <5 bins -> too short
        return None
    units = spikes_by_mouse[mouse]
    M = np.empty((len(edges) - 1, len(units)))
    for j, sp in enumerate(units):
        c, _ = np.histogram(sp, bins=edges)
        M[:, j] = c / BIN                    # Hz
    if SIG_BINS > 0:
        M = gaussian_filter1d(M, SIG_BINS, axis=0)
    return M


# ---- OpenSim kinematics target ---------------------------------------------
def parse_sto_kin(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    try:
        ei = next(i for i, l in enumerate(lines) if l.strip() == "endheader")
    except StopIteration:
        return None
    cols = lines[ei + 1].split("\t")
    rows = []
    for ln in lines[ei + 2:]:
        p = ln.split("\t")
        if len(p) == len(cols):
            try:
                rows.append([float(x) for x in p])
            except ValueError:
                pass
    if len(rows) < 5:
        return None
    arr = np.array(rows, float)
    cm = {c: arr[:, i] for i, c in enumerate(cols)}
    kk = [c for c in cols if "/value" in c or "/speed" in c]
    return np.column_stack([cm[k] for k in kk]) if kk else None


opensim_kin = {}     # gid -> (T,k) raw kinematics
for sto in SIM_DIR.glob("*/muscle_solution_*.sto"):
    gid = int(sto.stem.split("_")[-1])
    if gid not in reach_meta:
        continue
    k = parse_sto_kin(sto)
    if k is not None:
        opensim_kin[gid] = k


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


def decode_target(build_pairs, label):
    """build_pairs(mouse) -> (Xr, Yr, gids) ; runs CV decode + null per mouse."""
    mat_mice = sorted({int(p.stem.split("_")[1])
                       for p in MAT_DIR.glob("mouse_*_neural.mat")})
    rows = []
    print(f"\n########## {label} ##########")
    for m in mat_mice:
        Xr, Yr, gids = build_pairs(m)
        if len(Xr) < MIN_REACH:
            print(f"  M{m}: only {len(Xr)} usable reaches, skipped"); continue
        obs = cv_r2(Xr, Yr)
        null = np.array([cv_r2(Xr, [Yr[i] for i in rng.permutation(len(Yr))])
                         for _ in range(N_PERM)])
        p = (1.0 + np.sum(null >= obs)) / (N_PERM + 1.0)
        n_neur = Xr[0].shape[1]
        rows.append(dict(mouse=m, n=len(Xr), n_neur=n_neur, r2=obs,
                         null_mean=float(null.mean()),
                         null_p95=float(np.percentile(null, 95)), p=p))
        print(f"  M{m}: reaches={len(Xr)} neurons={n_neur}  "
              f"R2={obs:.3f}  null={null.mean():.3f}  p={p:.4f}"
              f"{'  *' if p < 0.05 else ''}")
    if rows:
        r2s = np.array([r["r2"] for r in rows])
        nsig = sum(r["p"] < 0.05 for r in rows)
        print(f"  >>> mean R2={r2s.mean():.3f} +/- {r2s.std()/np.sqrt(len(r2s)):.3f} SEM"
              f"  |  {nsig}/{len(rows)} mice significant")
    return rows


# ---- target builders -------------------------------------------------------
def build_opensim(m):
    Xr, Yr, gids = [], [], []
    for gid, meta in reach_meta.items():
        if meta["mouse"] != m or meta["beh"] != "success" or gid not in opensim_kin:
            continue
        t0, t1 = reach_window_ephys(meta, "init")
        M = m1_reach(m, t0, t1)
        if M is None:
            continue
        Xr.append(resample(M)); Yr.append(resample(opensim_kin[gid])); gids.append(gid)
    return Xr, Yr, gids


def build_paw(m):
    Xr, Yr, gids = [], [], []
    for gid, meta in reach_meta.items():
        if meta["mouse"] != m or meta["beh"] != "success":
            continue
        xp, yp = meta["xpos"], meta["ypos"]
        if xp.size < 5 or yp.size < 5 or not np.all(np.isfinite(xp)) or not np.all(np.isfinite(yp)):
            continue
        t0, t1 = reach_window_ephys(meta, "max")
        M = m1_reach(m, t0, t1)
        if M is None:
            continue
        paw = np.column_stack([xp, yp])
        Xr.append(resample(M)); Yr.append(resample(paw)); gids.append(gid)
    return Xr, Yr, gids


def plot(rows, fname, title):
    rows = sorted(rows, key=lambda r: r["r2"], reverse=True)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.2), 5.5))
    ax.bar(x, [r["r2"] for r in rows], color="#3182bd", zorder=3, label="decode R² (CV)")
    ax.scatter(x, [r["null_p95"] for r in rows], color="black", marker="_", s=200,
               zorder=5, label="null 95th pct")
    for xi, r in zip(x, rows):
        if r["p"] < 0.05:
            ax.text(xi, max(r["r2"], r["null_p95"]) + 0.01, "*", ha="center", fontsize=14)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"M{r['mouse']}\n{r['n']}r/{r['n_neur']}n" for r in rows], fontsize=8)
    ax.set_ylabel("Decoding R² (variance-weighted)")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {OUT / fname}")


if __name__ == "__main__":
    rows_a = decode_target(build_opensim,
                           "A) OpenSim kinematics  (M1 windowed to [reachInit,reachEnd])")
    if rows_a:
        plot(rows_a, "decode_kinematics_rebuilt_opensim.png",
             "Rebuilt M1 (reach-windowed) -> OpenSim kinematics decode")
    rows_b = decode_target(build_paw,
                           "B) Paw trajectory  (M1 windowed to [reachMax,reachEnd])")
    if rows_b:
        plot(rows_b, "decode_kinematics_rebuilt_paw.png",
             "Rebuilt M1 (reach-windowed) -> paw trajectory decode")

    print("\n==== COMPARISON vs original mis-aligned rasters ====")
    print("  original decode_kinematics.py:  mean R²=0.058,  0/8 mice significant")
    for tag, rows in (("OpenSim", rows_a), ("Paw", rows_b)):
        if rows:
            r2s = np.array([r["r2"] for r in rows])
            nsig = sum(r["p"] < 0.05 for r in rows)
            print(f"  rebuilt [{tag:7}]:  mean R²={r2s.mean():.3f},  "
                  f"{nsig}/{len(rows)} mice significant")
