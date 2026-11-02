"""
alignment_summary_figure.py
===========================
Headline figures for M1_ALIGNMENT_REPORT.md, built from the two summary JSONs
produced by metric_correlation_report_qc.py and m1_alignment_fix.py.

  report_alignment_summary.png/.svg
      A  significant-test counts, 4 conditions
      B  Pearson r heatmap, M1<->model, good reaches, before vs after the fix
      C  granularity behaviour of the survivors (real effect vs small-n mirage)

  report_alignment_m1_shift.png/.svg
      M1's own five metrics, true-reach window vs model window, per mouse.

Run in the myosuite env:
    cd scripts/mouse_data && python alignment_summary_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

C_MLP, C_RNN = "#ff7f0e", "#1f77b4"
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
# schemes ordered by statistical power (n), which is what the granularity test needs
SCHEMES = ["extremes", "no_outlier", "all8", "chunks10", "chunks5"]
SCHEME_LAB = {"extremes": "extremes\n(n=4)", "no_outlier": "no_outlier\n(n=7)",
              "all8": "all8\n(n=8)", "chunks10": "chunks10\n(n=15)",
              "chunks5": "chunks5\n(n=33)"}
M1_PAIRS = ["MLP-M1", "RNN-M1"]

old = json.load(open(HERE / "report_summary_qc.json"))["summary"]
new = json.load(open(HERE / "report_summary_aligned.json"))["summary"]
OLD = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in old}
NEW = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in new}


def counts(idx, variant, pairs):
    sig = sum(1 for k, s in idx.items()
              if k[0] == variant and k[3] in pairs and s["p"] < 0.05)
    tot = sum(1 for k in idx if k[0] == variant and k[3] in pairs)
    return sig, tot


# ── figure 1 ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16.5, 9.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.30)

# --- A: significant counts -------------------------------------------------
axA = fig.add_subplot(gs[0, 0])
conds = [("true-reach\nall", OLD, "all"), ("true-reach\ngood", OLD, "keep"),
         ("aligned\nall", NEW, "all"), ("aligned\ngood", NEW, "keep")]
m1v = [counts(i, v, M1_PAIRS)[0] for _, i, v in conds]
rmv = [counts(i, v, ["RNN-MLP"])[0] for _, i, v in conds]
x = np.arange(len(conds)); w = 0.38
axA.bar(x - w / 2, m1v, w, color="#c0392b", label="M1↔model (of 50)", zorder=3)
axA.bar(x + w / 2, rmv, w, color="#2ca02c", label="RNN↔MLP (of 25)", zorder=3)
axA.axhline(2.5, color="#c0392b", lw=1.1, ls="--", zorder=2)
axA.text(-0.42, 2.9, "chance (50×0.05)", fontsize=7, color="#c0392b", ha="left")
for xi, (a, b) in enumerate(zip(m1v, rmv)):
    axA.text(xi - w / 2, a + 0.25, str(a), ha="center", fontsize=9, fontweight="bold")
    axA.text(xi + w / 2, b + 0.25, str(b), ha="center", fontsize=9, fontweight="bold")
axA.set_xticks(x); axA.set_xticklabels([c[0] for c in conds], fontsize=8.5)
axA.set_ylabel("significant tests (p<0.05)", fontsize=9)
axA.set_title("A  Significant correlations", fontsize=11, loc="left", fontweight="bold")
axA.legend(fontsize=8, frameon=False, loc="upper left")
axA.set_ylim(0, 16); axA.spines[["top", "right"]].set_visible(False)
axA.grid(axis="y", alpha=0.25, ls="--", zorder=0)

# --- B: r heatmaps, M1<->model, good reaches, before vs after ---------------
norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
for col, (idx, tag) in enumerate([(OLD, "before — M1 on the true reach"),
                                  (NEW, "after — M1 on the model window")]):
    axB = fig.add_subplot(gs[0, 1 + col])
    rows = [f"{m}\n{p.split('-')[0]}" for m in METRICS for p in M1_PAIRS]
    Z = np.full((len(rows), len(SCHEMES)), np.nan)
    P = np.zeros_like(Z, bool)
    for i, (m, p) in enumerate([(m, p) for m in METRICS for p in M1_PAIRS]):
        for j, s in enumerate(SCHEMES):
            r = idx.get(("keep", s, m, p))
            if r:
                Z[i, j] = r["r"]; P[i, j] = r["p"] < 0.05
    im = axB.imshow(Z, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                axB.text(j, i, f"{Z[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                         fontweight="bold" if P[i, j] else "normal",
                         color="white" if abs(Z[i, j]) > 0.55 else "black")
                if P[i, j]:
                    axB.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                                edgecolor="black", lw=2.0, zorder=5))
    axB.set_xticks(range(len(SCHEMES)))
    axB.set_xticklabels([SCHEME_LAB[s] for s in SCHEMES], fontsize=7)
    axB.set_yticks(range(len(rows)))
    axB.set_yticklabels(rows if col == 0 else [""] * len(rows), fontsize=6.5)
    axB.set_title(f"{'B' if col == 0 else ' '}  {tag}", fontsize=10, loc="left",
                  fontweight="bold" if col == 0 else "normal")
    axB.set_xticks(np.arange(-.5, len(SCHEMES), 1), minor=True)
    axB.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    axB.grid(which="minor", color="white", lw=1.2); axB.tick_params(which="minor", size=0)
    if col == 1:
        fig.colorbar(im, ax=axB, fraction=0.035, pad=0.03).set_label("Pearson r", fontsize=8)

# --- C: granularity behaviour ----------------------------------------------
CASES = [("R2_skew", "MLP-M1", C_MLP, "R²_skew  MLP↔M1", "survives every granularity"),
         ("Circulation", "RNN-M1", C_RNN, "Circulation  RNN↔M1", "per-mouse only → mirage"),
         ("Tangling", "MLP-M1", "#7f7f7f", "Tangling  MLP↔M1", "was the old headline")]
for k, (metric, pair, colr, title, sub) in enumerate(CASES):
    axC = fig.add_subplot(gs[1, k])
    for idx, ls, mk, lab in [(OLD, "--", "o", "before (true reach)"),
                             (NEW, "-", "s", "after (aligned)")]:
        rs, ps = [], []
        for s in SCHEMES:
            e = idx.get(("keep", s, metric, pair))
            rs.append(e["r"] if e else np.nan); ps.append(e["p"] if e else np.nan)
        rs, ps = np.array(rs), np.array(ps)
        axC.plot(range(len(SCHEMES)), rs, ls, marker=mk, color=colr, lw=2.0, ms=7,
                 alpha=1.0 if ls == "-" else 0.45, label=lab, zorder=3)
        for j, (r_, p_) in enumerate(zip(rs, ps)):
            if np.isfinite(p_) and p_ < 0.05:
                axC.scatter([j], [r_], s=190, facecolor="none", edgecolor="black",
                            lw=1.8, zorder=4)
    axC.axhline(0, color="0.4", lw=1.0, zorder=1)
    axC.set_ylim(-1.05, 1.05)
    axC.set_xticks(range(len(SCHEMES)))
    axC.set_xticklabels([SCHEME_LAB[s] for s in SCHEMES], fontsize=7)
    axC.set_ylabel("Pearson r", fontsize=9)
    axC.set_title(f"{'C  ' if k == 0 else ''}{title}\n{sub}", fontsize=10, loc="left",
                  fontweight="bold" if k == 0 else "normal")
    axC.spines[["top", "right"]].set_visible(False); axC.grid(alpha=0.25, ls="--")
    if k == 0:
        axC.legend(fontsize=8, frameon=False, loc="lower right")
        axC.text(0.02, 0.95, "○ = p<0.05", transform=axC.transAxes, fontsize=7.5, va="top")
    axC.text(0.5, -0.30, "← fewer points        more points →", transform=axC.transAxes,
             fontsize=7, ha="center", color="0.4")

fig.suptitle("M1 alignment fix — effect on rotation-metric correlations (good reaches, useData==1)",
             fontsize=14, y=0.975)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"report_alignment_summary.{ext}", dpi=170, bbox_inches="tight")
plt.close(fig)
print("Saved report_alignment_summary.png/.svg")

# ── figure 2: M1's own metrics move ──────────────────────────────────────────
old_pm = json.load(open(HERE / "report_summary_qc.json"))["per_mouse"]
new_pm = json.load(open(HERE / "report_summary_aligned.json"))["per_mouse"]
KEYS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
        ("r2_skew", "R²_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]

fig, axes = plt.subplots(1, 5, figsize=(19, 3.9))
for ax, (mk, mlab) in zip(axes, KEYS):
    for variant, colr, mkr in (("all", "#7f7f7f", "o"), ("keep", "#c0392b", "s")):
        o = {r["mouse"]: r for r in old_pm[variant]}
        n = {r["mouse"]: r for r in new_pm[variant]}
        common = sorted(set(o) & set(n), key=int)
        a = np.array([o[m]["vals"][mk]["m1_new"] for m in common], float)
        b = np.array([n[m]["vals"][mk]["m1_new"] for m in common], float)
        ax.scatter(a, b, s=52, color=colr, marker=mkr, alpha=0.85, zorder=3,
                   label="all reaches" if variant == "all" else "good reaches")
        if variant == "keep":
            for m, xv, yv in zip(common, a, b):
                ax.annotate(f"M{m}", (xv, yv), fontsize=6, xytext=(3, 3),
                            textcoords="offset points", color=colr)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], color="0.75", lw=1, ls="--", zorder=1)
    if mk == "tangling":
        ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("true-reach window", fontsize=8.5)
    ax.set_ylabel("model window (aligned)", fontsize=8.5)
    ax.set_title(mlab, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.22, ls="--")
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("M1's own rotation metrics: true-reach window vs model window (one point per mouse)",
             fontsize=13, y=1.04)
plt.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(OUT / f"report_alignment_m1_shift.{ext}", dpi=170, bbox_inches="tight")
plt.close(fig)
print("Saved report_alignment_m1_shift.png/.svg")
