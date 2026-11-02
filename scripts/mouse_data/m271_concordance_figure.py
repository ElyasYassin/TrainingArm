"""
m271_concordance_figure.py
==========================
M271 sits at the least-rotational extreme of M1 *and* of both trained policies,
on 12 of 15 metric x system cells. This figure shows that directly and reports
what the label-permutation null actually says about it.

    A  every mouse on every metric, per system, oriented so LEFT = least
       rotational. M271 highlighted. The resemblance is the vertical alignment
       of the orange dot down the three columns.
    B  permutation null for the concordance statistic (mouse labels shuffled
       inside RNN and MLP, M1 fixed), with the observed value marked.

Numbers come from m271_concordance_test.py; run that first (it writes
m271_concordance_test.json and prints the same statistics).

Outputs (figures_mouse_ephys/):
    report_m271_concordance.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python m271_concordance_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

TARGET = "271"
C_HI, C_OTHER, C_BAD = "#d1590d", "#9aa5a0", "#a63329"
SYSTEMS = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP")]
METRICS = [("eigscore", "Complex-eig", -1), ("antisym", "Antisymmetry", -1),
           ("r2_skew", "R²_skew", -1), ("circ", "Circulation", -1),
           ("tangling", "Tangling", +1)]
N_PERM = 20000
RNG = np.random.default_rng(0)

rows = json.load(open(HERE / "report_summary_aligned.json"))["per_mouse"]["keep"]
mice = [r["mouse"] for r in rows]
ti = mice.index(TARGET)
n = len(mice)


def oriented(mk, sk, sgn):
    """Values signed so HIGHER = less rotational, then scaled to [0,1]."""
    v = np.array([sgn * r["vals"][mk][sk] for r in rows], float)
    lo, hi = v.min(), v.max()
    z = (v - lo) / (hi - lo if hi > lo else 1)
    return v, 1.0 - z   # left = least rotational


def ranks(v):
    o = np.argsort(-v)
    r = np.empty(n, int); r[o] = np.arange(1, n + 1)
    return r


fig = plt.figure(figsize=(15.2, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.0], wspace=.24, top=.80)

# ── A: small multiples ──────────────────────────────────────────────────────
gsa = gs[0, 0].subgridspec(len(METRICS), len(SYSTEMS), hspace=.62, wspace=.16)
concordant = 0
for i, (mk, mlab, sgn) in enumerate(METRICS):
    for j, (sk, slab) in enumerate(SYSTEMS):
        ax = fig.add_subplot(gsa[i, j])
        raw, z = oriented(mk, sk, sgn)
        rk = ranks(raw)[ti]
        good = rk <= 2
        concordant += good
        for k in range(n):
            if k == ti:
                continue
            ax.scatter(z[k], 0, s=34, color=C_OTHER, alpha=.75,
                       edgecolor="white", linewidth=.6, zorder=2)
        ax.scatter(z[ti], 0, s=132, color=C_HI if good else C_BAD, zorder=4,
                   edgecolor="white", linewidth=1.2, marker="o")
        ax.annotate(f"{rk}/{n}", (z[ti], 0), textcoords="offset points",
                    xytext=(0, 13), ha="center", fontsize=8.5, fontweight="bold",
                    color=C_HI if good else C_BAD)
        ax.set_xlim(-.09, 1.09); ax.set_ylim(-.5, .82)
        ax.set_yticks([]); ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(0, color="#dfe4e1", lw=1.1, zorder=1)
        if i == 0:
            ax.set_title(slab, fontsize=11.5, fontweight="bold", pad=9)
        if j == 0:
            ax.text(-.14, 0, mlab, transform=ax.transAxes, ha="right",
                    va="center", fontsize=10)
        if i == len(METRICS) - 1:
            ax.text(0, -.42, "least\nrotational", fontsize=7.5, color="#8a938f",
                    ha="left", va="top")
            ax.text(1, -.42, "most\nrotational", fontsize=7.5, color="#8a938f",
                    ha="right", va="top")

fig.text(.055, .945, "A  Where M271 sits, mouse by mouse", fontsize=12.5,
         fontweight="bold", ha="left")
fig.text(.055, .905,
         f"each dot is one of the {n} mice · orange = M271 in the two most extreme · "
         f"red = M271 pointing the other way\nmodel window, good reaches (v2)",
         fontsize=9, ha="left", color="#5e6a66")

# ── B: permutation null ─────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
R = {(mk, sk): ranks(oriented(mk, sk, sgn)[0])
     for mk, _, sgn in METRICS for sk, _ in SYSTEMS}


def concord(pr, pm):
    s = 0
    for mk, _, _ in METRICS:
        a = R[(mk, "m1_new")][ti]
        s += abs(R[(mk, "rnn")][pr][ti] - a) + abs(R[(mk, "mlp")][pm][ti] - a)
    return s


ident = np.arange(n)
obs = concord(ident, ident)
null = np.array([concord(RNG.permutation(n), RNG.permutation(n))
                 for _ in range(N_PERM)])
p = (np.sum(null <= obs) + 1) / (N_PERM + 1)

ax.hist(null, bins=np.arange(null.min() - .5, null.max() + 1.5, 2),
        color="#c7cfd9", edgecolor="white", linewidth=.6)
ax.axvline(obs, color=C_HI, lw=2.6, zorder=3)
ax.annotate(f"observed\n{obs}", (obs, ax.get_ylim()[1] * .82),
            textcoords="offset points", xytext=(10, 0), color=C_HI,
            fontsize=10, fontweight="bold", va="center")
ax.set_xlabel("Σ |rank in model − rank in M1|   (lower = more alike)")
ax.set_ylabel(f"permutations (of {N_PERM:,})")
ax.set_title("B  Is the resemblance more than chance?\n"
             "mouse labels shuffled inside RNN and MLP, M1 held fixed",
             fontsize=11.5, loc="left")
ax.grid(alpha=.25, axis="y")
ax.text(.97, .58,
        f"p = {p:.3f}\nnull mean {null.mean():.1f}\n"
        f"{concordant} of 15 cells\nin the top 2",
        transform=ax.transAxes, ha="right", va="top", fontsize=10,
        bbox=dict(boxstyle="round,pad=.5", facecolor="#f2f4f3",
                  edgecolor="#d5dcd8"))

fig.suptitle("M271 is the least-rotational mouse in M1 and in both policies — "
             "borderline against a permutation null", fontsize=13.5, y=1.015)
for ext in ("png", "svg"):
    q = OUT / f"report_m271_concordance.{ext}"
    fig.savefig(q, dpi=170 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {q.name}")

print(f"\nconcordant cells (rank <= 2): {concordant}/15")
print(f"observed concordance {obs}, null mean {null.mean():.1f} "
      f"(sd {null.std():.1f}), p = {p:.4f}")
