"""
aligned_v2_summary_figure.py
============================
The three things the 2026-08-30 aligned-v2 re-run settled, in one figure.

    A  the mirage test -- every M1<->model correlation as a function of how many
       points it is measured on. A real effect holds or grows as points are
       added; a small-n mirage collapses. R2_skew MLP<->M1 does the first thing,
       Circulation RNN<->M1 does the second, and the 7/50 headline count cannot
       tell them apart.
    B  M271's rank recovery -- Mazen's re-review restores it as the extreme
       low-rotation mouse, in the ratio metrics but not in tangling.
    C  significant M1<->model tests across both corrections, window x filter.

Reads report_summary_aligned.json (v2, model window),
aligned_v1_archive/report_summary_aligned.json (v1) and report_summary_qc.json
(true-reach window). Recomputes nothing.

Outputs (figures_mouse_ephys/):
    report_aligned_v2_summary.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python aligned_v2_summary_figure.py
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

C_MLP, C_RNN, C_DIM = "#ff7f0e", "#1f77b4", "#c3c8cc"
C_GOOD, C_BAD = "#2f7d5c", "#a63329"

# ordered by how many points the scheme yields, which is the whole point of A
LADDER = [("extremes", 4), ("no_outlier", 7), ("all8", 8),
          ("chunks10", 18), ("chunks5", 39)]
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
RATIOS = ["Complex-eig", "Antisymmetry", "R2_skew", "Circulation"]


def load(p):
    d = json.load(open(p))
    return d["summary"] if isinstance(d, dict) else d, d.get("per_mouse")


S_V2, PM_V2 = load(HERE / "report_summary_aligned.json")
S_V1, PM_V1 = load(HERE / "aligned_v1_archive" / "report_summary_aligned.json")
S_QC, PM_QC = load(HERE / "report_summary_qc.json")
IDX = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in S_V2}


def n_sig(summary, variant):
    return sum(1 for s in summary if s["variant"] == variant
               and s["pair"] != "RNN-MLP" and s["p"] < 0.05)


fig = plt.figure(figsize=(16.5, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 0.8], wspace=.42)

# ── A: the mirage test ──────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
xs = np.arange(len(LADDER))
HERO = {("R2_skew", "MLP-M1"): (C_MLP, 2.6, "-", "R²_skew  MLP↔M1"),
        ("Complex-eig", "MLP-M1"): (C_MLP, 1.7, "--", "Complex-eig  MLP↔M1"),
        ("Circulation", "RNN-M1"): (C_RNN, 2.6, "-", "Circulation  RNN↔M1")}

for met in METRICS:
    for pair in ("MLP-M1", "RNN-M1"):
        ys, sig = [], []
        for sc, _ in LADDER:
            e = IDX.get(("keep", sc, met, pair))
            ys.append(e["r"] if e else np.nan)
            sig.append(bool(e and e["p"] < 0.05))
        style = HERO.get((met, pair))
        col, lw, ls, lab = style if style else (C_DIM, 1.0, "-", None)
        ax.plot(xs, ys, ls, color=col, lw=lw, zorder=3 if style else 1,
                alpha=1 if style else .8, label=lab)
        if style:
            ax.scatter(xs, ys, s=[52 if s else 26 for s in sig], color=col,
                       edgecolor="white", linewidth=.9, zorder=4)
            for x, y, s in zip(xs, ys, sig):
                if s:
                    ax.annotate("$*$", (x, y), textcoords="offset points",
                                xytext=(0, 9), ha="center", color=col,
                                fontsize=13, zorder=5)

ax.axhline(0, color="#555", lw=.9, zorder=2)
ax.set_xticks(xs)
ax.set_xticklabels([f"{sc}\nn={n}" for sc, n in LADDER], fontsize=9)
ax.set_ylabel("Pearson r  —  M1 vs model")
ax.set_xlabel("points the correlation is measured on  →")
ax.set_title("A  The mirage test: does it survive more points?\n"
             "model window, good reaches (v2); grey = the other 7 M1↔model tests",
             fontsize=11, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="lower left")
ax.grid(alpha=.25)
ax.set_ylim(-1.05, 1.15)
ax.annotate("holds and grows\n= real effect", (4, .51), textcoords="offset points",
            xytext=(-6, 26), ha="right", fontsize=8.5, color=C_MLP)
ax.annotate("collapses at the\nbest-powered level\n= small-n mirage",
            (4, -.04), textcoords="offset points", xytext=(-8, -46), ha="right",
            fontsize=8.5, color=C_RNN)

# ── B: M271 rank recovery ───────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
MKEY = {"Complex-eig": "eigscore", "Antisymmetry": "antisym",
        "R2_skew": "r2_skew", "Circulation": "circ", "Tangling": "tangling"}


def rank271(per_mouse, mk, ascending=True):
    rows = per_mouse["keep"]
    order = sorted(rows, key=lambda r: r["vals"][mk]["m1_new"], reverse=not ascending)
    return [r["mouse"] for r in order].index("271") + 1


ends = []
for met in METRICS:
    asc = met != "Tangling"          # low is extreme for ratios, high for tangling
    a = rank271(PM_V1, MKEY[met], asc)
    b = rank271(PM_V2, MKEY[met], asc)
    col = C_GOOD if b < a else (C_BAD if b > a else "#8a938f")
    if met == "Tangling":
        col = "#8a938f"
    ax.plot([0, 1], [a, b], "-", color=col, lw=2.1, zorder=2, alpha=.9)
    ax.scatter([0, 1], [a, b], s=64, color=col, edgecolor="white",
               linewidth=1.1, zorder=3)
    ends.append((b, met, col))

# several metrics land on the same rank, so stack their labels instead of
# letting them print on top of each other
ends.sort(key=lambda t: (t[0], t[1]))
prev_y = None
for b, met, col in ends:
    y = b if prev_y is None or b - prev_y >= .42 else prev_y + .42
    prev_y = y
    ax.annotate(met, (1, y), textcoords="offset points", xytext=(12, 0),
                va="center", fontsize=9, color=col)
    if abs(y - b) > 1e-6:
        ax.plot([1, 1.09], [b, y], "-", color=col, lw=.8, alpha=.55, zorder=1,
                clip_on=False)

ax.set_xticks([0, 1])
ax.set_xticklabels(["v1 screen\n(Jesse)", "v2 screen\n(+ Mazen's review)"], fontsize=9)
ax.set_xlim(-.22, 1.78)
ax.invert_yaxis()
ax.set_yticks(range(1, 9))
ax.set_ylabel("M271's rank among the 8 mice\n(1 = most extreme)")
ax.set_title("B  M271 recovered — in the ratio metrics\n"
             "M1, model window; 1 = lowest rotation (highest tangling)",
             fontsize=11, loc="left")
ax.grid(alpha=.25, axis="y")

# ── C: the 2x2 ──────────────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
cells = [[n_sig(S_QC, "all"), n_sig(S_QC, "keep")],
         [n_sig(S_V2, "all"), n_sig(S_V2, "keep")]]
ax.imshow([[c / 50 for c in row] for row in cells], cmap="BuPu",
          vmin=0, vmax=.25, aspect="auto")
for i in range(2):
    for j in range(2):
        v = cells[i][j]
        ax.text(j, i, f"{v}/50", ha="center", va="center", fontsize=17,
                fontweight="bold", color="#16191a")
ax.text(1, 1.30, "4 of these 7 are the\nCirculation mirage", ha="center",
        fontsize=8.5, color=C_RNN)
ax.set_xticks([0, 1]); ax.set_xticklabels(["all 409\nreaches", "good reaches\n(v2)"], fontsize=9)
ax.set_yticks([0, 1]); ax.set_yticklabels(["true reach\nwindow", "model window\n(aligned)"], fontsize=9)
ax.set_title("C  Significant M1↔model tests\n50 tests per cell", fontsize=11, loc="left")
ax.set_xlim(-.5, 1.5); ax.set_ylim(1.75, -.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)

fig.suptitle("Aligned re-run under the v2 reach screen — 2026-08-30", fontsize=13, y=1.03)
for ext in ("png", "svg"):
    p = OUT / f"report_aligned_v2_summary.{ext}"
    fig.savefig(p, dpi=170 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print("\nA — ladder, model window + v2 keep:")
for (met, pair) in HERO:
    print(f"  {met:12s}{pair:8s}" + "".join(
        f"  {IDX[('keep', sc, met, pair)]['r']:+.2f}"
        f"{'*' if IDX[('keep', sc, met, pair)]['p'] < 0.05 else ' '}(n={n})"
        for sc, n in LADDER))
print("\nB — M271 rank, v1 -> v2 (model window, good reaches):")
for met in METRICS:
    asc = met != "Tangling"
    print(f"  {met:13s}{rank271(PM_V1, MKEY[met], asc)}/8 -> "
          f"{rank271(PM_V2, MKEY[met], asc)}/8")
print(f"\nC — {cells[0][0]}/50, {cells[0][1]}/50 (true reach) | "
      f"{cells[1][0]}/50, {cells[1][1]}/50 (model window)")
