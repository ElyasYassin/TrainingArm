"""
neuron_sensory_corr.py
======================
Correlation between single M1 neurons and proprioceptive SENSORY FEEDBACK.

For each session in IndividualData/ (neural + kinematics already aligned per reach):
  - bin each neuron's 2000x1ms raster -> T=50 firing-rate bins
  - resample each sensory signal (521 -> T=50)
  - z-score every channel WITHIN each reach (so we measure temporal co-modulation
    over the reach, not reach-to-reach offsets), then concatenate reaches
  - Pearson r between every (neuron, sensory-signal) pair
Sensory feedback = 4 joint angles + their velocities (proprioception) and the
3D paw position + velocity (limb-endpoint feedback).

A reach-shuffle null (pair neuron reaches with the wrong kinematic reaches)
gives the chance level of |r|.

Run:  cd scripts/mouse_data && python neuron_sensory_corr.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = 50                     # common timesteps per reach
N_PERM = 200
DATA = Path("IndividualData")
OUT = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

SENSORY = [
    "shoulder_elv_angle_value", "shoulder_extension_angle_value",
    "shoulder_rotation_angle_value", "humerus_ulna_elbow_flex_value",
    "shoulder_elv_angle_value_speed", "shoulder_extension_angle_value_speed",
    "shoulder_rotation_angle_value_speed", "humerus_ulna_elbow_flex_value_speed",
    "paw_x", "paw_y", "paw_z", "paw_x_speed", "paw_y_speed", "paw_z_speed",
]
LABELS = [
    "sh.elv θ", "sh.ext θ", "sh.rot θ", "elbow θ",
    "sh.elv ω", "sh.ext ω", "sh.rot ω", "elbow ω",
    "paw x", "paw y", "paw z", "paw vx", "paw vy", "paw vz",
]


def zscore_cols(M):
    mu = M.mean(0); sd = M.std(0)
    sd[sd < 1e-8] = 1.0
    return (M - mu) / sd


def bin_raster(raster, T=T):
    r = np.asarray(raster, float)
    nb = (len(r) // T) * T
    return r[:nb].reshape(T, -1).mean(1)          # (T,) firing rate per bin


def resample(sig, T=T):
    s = np.asarray(sig, float)
    xo, xn = np.linspace(0, 1, len(s)), np.linspace(0, 1, T)
    return interp1d(xo, s)(xn)


def corr_matrix(N, K):
    """columns-vs-columns Pearson r. N:(S,nn) K:(S,ns) -> (nn,ns)."""
    Nc = N - N.mean(0); Kc = K - K.mean(0)
    num = Nc.T @ Kc
    den = np.sqrt((Nc**2).sum(0)[:, None] * (Kc**2).sum(0)[None, :]) + 1e-12
    return num / den


# ── build per-session concatenated matrices ──────────────────────────────────
all_rows, row_tags, per_signal_abs = [], [], []
null_abs = []
sessions = sorted(p.name for p in DATA.iterdir() if (p / "neural.json").exists())
print(f"sessions: {sessions}")

for sess in sessions:
    neu = json.load(open(DATA / sess / "neural.json"))
    kin = json.load(open(DATA / sess / "kinematics.json"))
    neurons = list(neu.keys())
    reaches = sorted(set(neu[neurons[0]]) & set(kin[SENSORY[0]]), key=int)
    if len(reaches) < 5:
        print(f"  {sess}: {len(reaches)} reaches, skip"); continue

    Nblocks, Kblocks = [], []
    for rid in reaches:
        Nr = np.column_stack([bin_raster(neu[nm][rid]) for nm in neurons])   # (T,nn)
        Kr = np.column_stack([resample(kin[s][rid]) for s in SENSORY])       # (T,ns)
        Nblocks.append(zscore_cols(Nr)); Kblocks.append(zscore_cols(Kr))
    N = np.vstack(Nblocks); K = np.vstack(Kblocks)

    C = corr_matrix(N, K)                                                    # (nn,ns)
    all_rows.append(C)
    row_tags += [f"{sess}:{nm}" for nm in neurons]
    per_signal_abs.append(np.abs(C))

    # reach-shuffle null: pair each neuron-reach with a wrong kin-reach
    for _ in range(N_PERM // 5):
        perm = rng.permutation(len(reaches))
        Ksh = np.vstack([Kblocks[p] for p in perm])
        null_abs.append(np.abs(corr_matrix(N, Ksh)).ravel())
    print(f"  {sess}: {len(neurons)} neurons x {len(reaches)} reaches  "
          f"mean|r|={np.abs(C).mean():.3f}  max|r|={np.abs(C).max():.3f}")

C_all = np.vstack(all_rows)                          # (total_neurons, n_sensory)
abs_all = np.abs(C_all)
null_abs = np.concatenate(null_abs)
null95 = np.percentile(null_abs, 95)
print(f"\nTOTAL neurons: {C_all.shape[0]}  |  null 95th pct |r| = {null95:.3f}")

# ── plot 1: heatmap of all neurons x sensory signals ─────────────────────────
order = np.argsort(-abs_all.max(1))                  # most-correlated neurons on top
M = C_all[order]
fig, ax = plt.subplots(figsize=(7, 10))
im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8,
               interpolation="nearest")
ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
ax.set_ylabel(f"M1 neurons (all sessions, n={M.shape[0]}, sorted by peak |r|)")
ax.axvline(7.5, color="k", lw=1)
ax.set_title("Single-neuron correlation with sensory feedback\n"
             "left: joint angle/velocity (proprioception)   right: paw position/velocity")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Pearson r")
plt.tight_layout()
p1 = OUT / "neuron_sensory_corr_heatmap.png"
plt.savefig(p1, dpi=160, bbox_inches="tight"); plt.close(fig)

# ── plot 2: per-signal summary ───────────────────────────────────────────────
mean_abs = abs_all.mean(0); frac_sig = (abs_all > null95).mean(0)
x = np.arange(len(SENSORY))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
a1.bar(x, mean_abs, color="#3182bd", zorder=3)
a1.axhline(null_abs.mean(), color="gray", ls="--", label=f"null mean ({null_abs.mean():.3f})")
a1.set_ylabel("mean |r| across neurons"); a1.legend(frameon=False, fontsize=8)
a1.set_title("How strongly does each sensory channel correlate with M1?")
a2.bar(x, frac_sig, color="#e6550d", zorder=3)
a2.set_ylabel(f"frac neurons |r| > null95 ({null95:.2f})")
a2.set_xticks(x); a2.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
for a in (a1, a2):
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    a.grid(axis="y", alpha=0.25, ls="--"); a.axvline(7.5, color="k", lw=0.8)
plt.tight_layout()
p2 = OUT / "neuron_sensory_corr_summary.png"
plt.savefig(p2, dpi=160, bbox_inches="tight"); plt.close(fig)

# ── top pairs ────────────────────────────────────────────────────────────────
flat = [(row_tags[i], LABELS[j], C_all[i, j])
        for i in range(C_all.shape[0]) for j in range(len(LABELS))]
flat.sort(key=lambda t: -abs(t[2]))
print("\nTop 15 neuron <-> sensory correlations:")
for tag, lab, r in flat[:15]:
    print(f"  {tag:22s}  {lab:9s}  r = {r:+.3f}")

frac_overall = (abs_all > null95).mean()
print(f"\nOverall: {frac_overall*100:.1f}% of (neuron,signal) pairs exceed null95.")
print(f"Saved {p1}\nSaved {p2}")
