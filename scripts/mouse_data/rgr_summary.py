"""
rgr_summary.py
==============
Summary bar chart of M1 rotational dynamics (RGR = R^2_skew / R^2_full) for all
16 mice with neural recordings. Values computed from jpca_mouse_ephys/*.mat over
all conditions per mouse (jPCA, TSTART=-0.3, TEND=0.3).

Only needs numpy + matplotlib (runs in base env):
    cd scripts/mouse_data && python rgr_summary.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)

# (mouse, n_conditions, RGR) — all conditions per mouse
DATA = [
    ("274",  5, 0.890), ("275",  4, 0.845), ("59",  14, 0.813),
    ("203", 27, 0.810), ("58",   8, 0.798), ("164",  8, 0.777),
    ("168", 29, 0.766), ("159", 21, 0.762), ("49",  21, 0.751),
    ("273", 29, 0.712), ("56",  22, 0.709), ("103", 11, 0.694),
    ("97",  15, 0.668), ("276", 13, 0.611), ("166", 15, 0.499),
    ("271", 33, 0.424),
]
DATA.sort(key=lambda r: r[2], reverse=True)

mice  = [f"M{m}" for m, _, _ in DATA]
ncond = [n for _, n, _ in DATA]
rgr   = np.array([v for _, _, v in DATA])
x     = np.arange(len(DATA))
mean  = rgr.mean()

# color low-condition mice (n<10) differently — less reliable
colors = ["#9ecae1" if n < 10 else "#3182bd" for n in ncond]

fig, ax = plt.subplots(figsize=(11, 5.5))
bars = ax.bar(x, rgr, color=colors, zorder=3)
ax.axhline(mean, color="crimson", ls="--", lw=1.4, zorder=4,
           label=f"mean = {mean:.2f}")
for b, n in zip(bars, ncond):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012,
            f"n={n}", ha="center", va="bottom", fontsize=7, color="#555")

ax.set_xticks(x); ax.set_xticklabels(mice, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("RGR  (R²_skew / R²_full)", fontsize=11)
ax.set_ylim(0, 1.0)
ax.set_title("Rotational dynamics of Real M1 — RGR per mouse "
             "(all 16 mice with recordings)\nlight bars = <10 conditions (less reliable)",
             fontsize=12)
ax.legend(fontsize=9, frameon=False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.25, ls="--")
plt.tight_layout()
out = OUT / "rgr_summary.png"
plt.savefig(out, dpi=160, bbox_inches="tight")
print(f"Saved {out}")
print(f"\nMean RGR = {mean:.3f}   range {rgr.min():.3f}-{rgr.max():.3f}   (n=16 mice)")
