"""
pop_sensory_cca.py
==================
Population-level coupling between the M1 population and sensory feedback,
ONE value per mouse/session. Sensory feedback is treated as a single grouped
block (all proprioceptive + paw channels together), not per-channel.

Method (per session, neural + kinematics already aligned per reach):
  - bin each neuron raster 2000 -> T=50 ; resample each sensory signal 521 -> T=50
  - z-score every channel within each reach ; concatenate reaches  (samples = reach*T)
  - PCA the M1 population (fit on train fold only) to N_COMP dims
  - CCA between M1-PCA and the sensory block
  - 5-fold CV SPLIT BY REACH: fit on train reaches, project held-out reaches,
    Pearson r of the 1st canonical variate pair  ->  cross-validated canonical r
  - reach-shuffle null: pair M1 reaches with wrong sensory reaches, recompute

Run:  cd scripts/mouse_data && python pop_sensory_cca.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = 50
N_COMP = 10            # M1 PCA dims before CCA (fit on train only)
N_PERM = 200
DATA = Path("IndividualData")
OUT = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)
SKIP = {"20230913"}    # byte-identical duplicate of 20221010
rng = np.random.default_rng(0)

SENSORY = [
    "shoulder_elv_angle_value", "shoulder_extension_angle_value",
    "shoulder_rotation_angle_value", "humerus_ulna_elbow_flex_value",
    "shoulder_elv_angle_value_speed", "shoulder_extension_angle_value_speed",
    "shoulder_rotation_angle_value_speed", "humerus_ulna_elbow_flex_value_speed",
    "paw_x", "paw_y", "paw_z", "paw_x_speed", "paw_y_speed", "paw_z_speed",
]


def zc(M):
    mu = M.mean(0); sd = M.std(0); sd[sd < 1e-8] = 1.0
    return (M - mu) / sd


def bin_raster(r, T=T):
    r = np.asarray(r, float); nb = (len(r) // T) * T
    return r[:nb].reshape(T, -1).mean(1)


def resample(s, T=T):
    s = np.asarray(s, float)
    return interp1d(np.linspace(0, 1, len(s)), s)(np.linspace(0, 1, T))


def cv_canon_r(Nb, Kb, n_comp=N_COMP, n_splits=5):
    """5-fold CV (by reach) 1st canonical correlation between M1 pop and sensory."""
    nR = len(Nb)
    kf = KFold(n_splits=min(n_splits, nR), shuffle=True, random_state=0)
    xs, ys = [], []
    for tr, te in kf.split(np.arange(nR)):
        Xtr = np.vstack([Nb[i] for i in tr]); Ytr = np.vstack([Kb[i] for i in tr])
        Xte = np.vstack([Nb[i] for i in te]); Yte = np.vstack([Kb[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        nc = min(n_comp, Xtr.shape[1], Xtr.shape[0] - 1)
        pca = PCA(n_components=nc).fit(Xtr)
        Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
        cca = CCA(n_components=1, max_iter=1000).fit(Ztr, Ytr)
        xc, yc = cca.transform(Zte, Yte)
        xs.append(xc.ravel()); ys.append(yc.ravel())
    r = pearsonr(np.concatenate(xs), np.concatenate(ys))[0]
    return abs(r)


# ── per-session population CCA ───────────────────────────────────────────────
sessions = sorted(p.name for p in DATA.iterdir()
                  if (p / "neural.json").exists() and p.name not in SKIP)
results = []
for sess in sessions:
    neu = json.load(open(DATA / sess / "neural.json"))
    kin = json.load(open(DATA / sess / "kinematics.json"))
    neurons = list(neu.keys())
    reaches = sorted(set(neu[neurons[0]]) & set(kin[SENSORY[0]]), key=int)
    if len(reaches) < 8:
        print(f"  {sess}: {len(reaches)} reaches, skip"); continue

    Nb = [zc(np.column_stack([bin_raster(neu[nm][r]) for nm in neurons])) for r in reaches]
    Kb = [zc(np.column_stack([resample(kin[s][r]) for s in SENSORY])) for r in reaches]

    obs = cv_canon_r(Nb, Kb)
    null = np.array([cv_canon_r(Nb, [Kb[i] for i in rng.permutation(len(Kb))])
                     for _ in range(N_PERM)])
    p = (1.0 + np.sum(null >= obs)) / (N_PERM + 1.0)
    results.append(dict(sess=sess, n=len(reaches), nn=len(neurons),
                        r=obs, null_mean=float(null.mean()),
                        null95=float(np.percentile(null, 95)), p=p))
    print(f"  {sess}: {len(neurons):3d} neurons x {len(reaches):3d} reaches  "
          f"canonical r={obs:.3f}  null={null.mean():.3f}  p={p:.4f}")

# ── plot ─────────────────────────────────────────────────────────────────────
results.sort(key=lambda d: -d["r"])
x = np.arange(len(results))
fig, ax = plt.subplots(figsize=(max(7, len(results) * 1.3), 5.5))
ax.bar(x, [d["r"] for d in results], color="#756bb1", zorder=3,
       label="M1 <-> sensory canonical r (CV)")
ax.scatter(x, [d["null95"] for d in results], color="black", marker="_", s=260,
           zorder=5, label="reach-shuffle null 95th pct")
for xi, d in zip(x, results):
    if d["p"] < 0.05:
        ax.text(xi, max(d["r"], d["null95"]) + 0.01, "*", ha="center", fontsize=15)
ax.set_xticks(x); ax.set_xticklabels([f"{d['sess']}\n{d['n']}r/{d['nn']}n" for d in results], fontsize=8)
ax.set_ylabel("Cross-validated 1st canonical correlation")
ax.set_title("Population M1 <-> sensory-feedback coupling (per mouse/session)\n"
             "sensory feedback grouped (joint angle+vel & paw pos+vel);  * p<0.05")
ax.axhline(0, color="gray", lw=0.8); ax.legend(frameon=False, fontsize=9)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.25, ls="--")
plt.tight_layout()
out = OUT / "pop_sensory_cca.png"
plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)

rs = np.array([d["r"] for d in results]); nsig = sum(d["p"] < 0.05 for d in results)
print(f"\nMean canonical r = {rs.mean():.3f} +/- {rs.std()/np.sqrt(len(rs)):.3f} (SEM)  "
      f"|  {nsig}/{len(results)} sessions significant (p<0.05)")
print(f"Saved {out}")
