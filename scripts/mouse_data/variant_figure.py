"""
variant_figure.py
=================
Does any trained architecture resemble M1? Four architectures, one figure.

    A  R2_skew M1<->model across sample size, all four architectures — the one
       candidate: positive everywhere, rising with n in all four
    B  Circulation M1<->model, same axes — significant only for one architecture
       and only where n is small; the contrast that makes A readable
    C  tangling per mouse, M1 through each architecture — the similarity that is
       an ordering rather than a correlation

Reads report_summary_variants.json; recomputes nothing.

Outputs (figures_mouse_ephys/):
    report_variant_m1.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python variant_figure.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

D = json.load(open(HERE / "report_summary_variants.json"))
I = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in D["summary"]}
ROWS = D["per_mouse"]["keep"]
LADDER = ["extremes", "no_outlier", "all8", "chunks10", "chunks5"]
MODELS = [("RNN", "GRU + MLP head", "#1f77b4"),
          ("GRUlin", "GRU + linear", "#4fa3d1"),
          ("pureRNN", "vanilla RNN", "#8c6bb1"),
          ("MLP", "feedforward", "#d1660d")]
SYSKEY = {"RNN": "rnn", "GRUlin": "gru_linear", "pureRNN": "pure_rnn", "mlp": "mlp",
          "MLP": "mlp"}
MICE = [r["mouse"] for r in ROWS]
MCOL = {m: plt.cm.tab10(i % 10) for i, m in enumerate(MICE)}

ns = [I[("keep", sc, "Tangling", "M1-MLP")]["n"] for sc in LADDER]
xs = np.arange(len(LADDER))

fig = plt.figure(figsize=(16.4, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=.28)


def ladder(ax, metric, title, note, note_col):
    for lab, sub, col in MODELS:
        ys, sig = [], []
        for sc in LADDER:
            e = I.get(("keep", sc, metric, f"M1-{lab}"))
            ys.append(e["r"] if e else np.nan)
            sig.append(bool(e and e["p"] < 0.05))
        ax.plot(xs, ys, "-", color=col, lw=2.3, label=f"{lab} — {sub}", zorder=3)
        ax.scatter(xs, ys, s=[70 if s else 30 for s in sig], color=col,
                   edgecolor="white", linewidth=.9, zorder=4)
        for x, y, s in zip(xs, ys, sig):
            if s:
                ax.annotate("$*$", (x, y), textcoords="offset points", xytext=(0, 9),
                            ha="center", color=col, fontsize=14, zorder=5)
    ax.axhline(0, color="#555", lw=.9, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{sc}\nn={n}" for sc, n in zip(LADDER, ns)], fontsize=8.5)
    ax.set_ylim(-.75, 1.05)
    ax.set_ylabel("Pearson r — M1 vs model")
    ax.set_xlabel("points the correlation is measured on  →")
    ax.set_title(title, fontsize=11.5, loc="left")
    ax.grid(alpha=.25)
    ax.text(.5, -.66, note, fontsize=9.5, color=note_col, fontweight="bold")


ax = fig.add_subplot(gs[0, 0])
ladder(ax, "R2_skew", "A  R²_skew — the one candidate\ngood reaches, model window",
       "positive in all four, rising with n in all four", "#2f7d5c")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")

ax = fig.add_subplot(gs[0, 1])
ladder(ax, "Circulation", "B  Circulation — the contrast\nsame axes, same reaches",
       "one architecture only, and gone by n=39", "#a63329")

# ---- C: tangling ----------------------------------------------------------
ax = fig.add_subplot(gs[0, 2])
order = ["m1_new", "gru_linear", "rnn", "pure_rnn", "mlp"]
labels = ["M1", "GRU+lin", "GRU+MLP", "pure RNN", "MLP"]
xt = np.arange(len(order))
for r in ROWS:
    y = [r["vals"]["tangling"][s] for s in order]
    ax.plot(xt, y, "-", color=MCOL[r["mouse"]], lw=1.2, alpha=.7, zorder=2)
    ax.scatter(xt, y, s=22, color=MCOL[r["mouse"]], zorder=3,
               edgecolor="white", linewidth=.5)
med = [st.median([r["vals"]["tangling"][s] for r in ROWS]) for s in order]
ax.plot(xt, med, "-", color="black", lw=2.6, zorder=4, label="median")
ax.set_yscale("log")
ax.set_xticks(xt)
ax.set_xticklabels(labels, fontsize=9, rotation=18, ha="right")
ax.set_ylabel("Tangling (log)")
ax.set_title("C  M1 is less tangled than every architecture\n"
             "8/8 mice against each, sign p=0.008", fontsize=11.5, loc="left")
ax.grid(alpha=.25, axis="y")
ax.legend(fontsize=8.5, frameon=False)
for i, v in enumerate(med):
    ax.annotate(f"{v:,.0f}", (i, v), textcoords="offset points", xytext=(0, -15),
                ha="center", fontsize=7.5)

fig.suptitle("Is there any similarity between the trained architectures and M1? — "
             "model window, v2 screen, 8 mice", fontsize=13.5, y=1.02)
for ext in ("png", "svg"):
    p = OUT / f"report_variant_m1.{ext}"
    fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

print("\nR2_skew M1<->model ladder:")
for lab, _, _ in MODELS:
    print(f"  {lab:9s}" + "".join(
        f"{I[('keep', sc, 'R2_skew', f'M1-{lab}')]['r']:+7.2f}"
        f"{'*' if I[('keep', sc, 'R2_skew', f'M1-{lab}')]['p'] < 0.05 else ' '}"
        for sc in LADDER))
print("\nmedian tangling:", {l: f"{v:,.0f}" for l, v in zip(labels, med)})
