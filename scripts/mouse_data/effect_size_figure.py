"""
effect_size_figure.py
=====================
Which rotation metrics correlate with M1, and by how much.

seed_figure.py panel C already ranks the mean r by metric and architecture, but
it carries no interval, no baseline, and no correction -- so it shows the
ordering without showing how far from zero any given cell actually sits.
This figure is the effect-size read:

    A  the across-seed tests as a forest plot -- mean r with its 95% CI,
       grouped by metric, ordered by the strongest architecture in each.
       Filled marker = p < 0.05 against zero; hollow grey = not significant.
       These are uncorrected: with 9 tests in A and 10 in B, read the interval
       rather than the threshold.

    B  the kept metrics that also have raw-signal baselines. The networks are
       a function of the proprioceptive input and are fitted to the muscle
       output, so a correlation the signals already carry is not the network's
       doing. The gap between the coloured points and the grey ones is the part
       that is. Circulation has no baseline here -- signal_vs_network_r2skew.py
       computes only R2_skew, Tangling and Antisymmetry -- so it appears in A
       only.

Restricted to R2_skew, Tangling and Circulation: the two dropped metrics
(Antisymmetry, Complex-eig) are read off the fitted dynamics matrix and inherit
RGR's flaw of being undercut by a near-zero r2_full.

Effect sizes are read from seed_correlation.json (networks, n = 20 trained
networks per architecture) and signal_vs_network_r2skew.json (raw signals,
n = 25 reach draws). Nothing is recomputed here.

Outputs (figures_mouse_ephys/):
    report_metric_effect_sizes.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python effect_size_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import t as tdist

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

T = json.load(open(HERE / "seed_correlation.json"))["results"]["_across_seed_tests"]
SIG = json.load(open(HERE / "signal_vs_network_r2skew.json"))

# palette shared with seed_figure.py so the two figures read as one set.
# GRU + MLP head is excluded: it is the one model whose readout is itself an
# MLP, so a difference between it and the feedforward model could come from the
# head rather than from recurrence. The three kept here all read out through a
# single linear layer from the activations being analysed, so recurrence
# (GRU + linear, vanilla RNN vs feedforward) and gating (GRU + linear vs
# vanilla RNN) are the only things that vary.
ARCH = [("GRUlin",  "GRU + linear", "#4fa3d1"),
        ("pureRNN", "vanilla RNN",  "#8c6bb1"),
        ("MLP",     "feedforward",  "#d1660d")]
SIGNALS = [("FEEDBACK (input)", "feedback (input)", "#6f7883"),
           ("MUSCLE (output)",  "muscle (output)",  "#aab1b9")]
# Antisymmetry and Complex-eig are excluded by construction, not by result:
# both read off the fitted dynamics matrix and so inherit RGR's flaw of being
# undercut by a near-zero r2_full. R2_skew, Tangling and Circulation are the
# three the metric audit kept.
METRICS = ["R2_skew", "Tangling", "Circulation"]
GREY = "#9aa2ab"
ALPHA = 0.05
ROW, GAP = 1.0, 1.0


def ci95(rec):
    """Half-width of the 95% CI on the mean."""
    return tdist.ppf(0.975, rec["n"] - 1) * rec["sd"] / np.sqrt(rec["n"])


def draw(ax, y, rec, colour, filled, marker="o"):
    """One point estimate with its 95% CI and a value label."""
    m, h = rec["mean"], ci95(rec)
    ax.plot([m - h, m + h], [y, y], "-", color=colour, lw=2.0, alpha=.85,
            zorder=3, solid_capstyle="butt")
    for e in (m - h, m + h):
        ax.plot([e, e], [y - .17, y + .17], "-", color=colour, lw=1.4, zorder=3)
    ax.scatter([m], [y], s=60, zorder=5, marker=marker,
               facecolor=colour if filled else "white",
               edgecolor=colour, linewidth=1.7)
    off = h + 0.022
    ax.annotate(f"{m:+.2f}", (m + (off if m >= 0 else -off), y),
                ha="left" if m >= 0 else "right", va="center",
                fontsize=8.8, color=colour,
                fontweight="bold" if filled else "normal")
    return m - h, m + h


def tidy(ax, lo, hi, xlabel, ticks, labels, seps):
    for s in seps:
        ax.axhline(s, color="#dfe3e8", lw=1.0, zorder=0)
    ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.invert_yaxis()
    ax.set_xlim(lo - 0.14, hi + 0.14)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.grid(alpha=.22, axis="x")
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


cells = [(mk, lab) for mk in METRICS for lab, _, _ in ARCH]

# metric order: strongest positive architecture first, so the figure reads as a
# ranking of "how much"
order = sorted(METRICS,
               key=lambda mk: max(T[f"{mk}|{lab}"]["mean"] for lab, _, _ in ARCH),
               reverse=True)

fig = plt.figure(figsize=(14.2, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=.22)

# ---------------------------------------------------------------- panel A ---
axA = fig.add_subplot(gs[0, 0])
lo = hi = 0.0
ticks, labels, seps, y = [], [], [], 0.0
for mk in order:
    ys = []
    for lab, _, col in ARCH:
        rec = T[f"{mk}|{lab}"]
        nominal = rec["p"] < ALPHA
        a, b = draw(axA, y, rec, col if nominal else GREY, nominal)
        lo, hi = min(lo, a), max(hi, b)
        ys.append(y); y += ROW
    ticks.append(float(np.mean(ys))); labels.append(mk)
    seps.append(y + GAP / 2 - ROW / 2); y += GAP
seps.pop()
tidy(axA, lo, hi, "mean r vs M1 across 20 trained networks   (95% CI)",
     ticks, labels, seps)
axA.set_title("A   Every metric x architecture, ordered by strongest effect",
              fontsize=11.5, loc="left", pad=10)

# ---------------------------------------------------------------- panel B ---
axB = fig.add_subplot(gs[0, 1])
SIG_METRICS = [mk for mk in order if f"{mk}|{SIGNALS[0][0]}" in SIG]

lo = hi = 0.0
ticks, labels, seps, y = [], [], [], 0.0
for mk in SIG_METRICS:
    ys = []
    for key, _, col in SIGNALS:
        rec = SIG[f"{mk}|{key}"]
        nominal = rec["p"] < ALPHA
        a, b = draw(axB, y, rec, col if nominal else GREY,
                    nominal, marker="s")
        lo, hi = min(lo, a), max(hi, b)
        ys.append(y); y += ROW
    for lab, _, col in ARCH:
        rec = SIG[f"{mk}|{lab}"]
        nominal = rec["p"] < ALPHA
        a, b = draw(axB, y, rec, col if nominal else GREY, nominal)
        lo, hi = min(lo, a), max(hi, b)
        ys.append(y); y += ROW
    ticks.append(float(np.mean(ys))); labels.append(mk)
    seps.append(y + GAP / 2 - ROW / 2); y += GAP
seps.pop()
tidy(axB, lo, hi, "mean r vs M1   (95% CI)", ticks, labels, seps)
axB.set_title("B   Networks vs the signals they map between",
              fontsize=11.5, loc="left", pad=10)

# ---------------------------------------------------------------- legend ----
arch_h = [Line2D([], [], marker="o", ls="none", ms=8, color=col,
                 markeredgecolor=col, label=sub) for _, sub, col in ARCH]
sig_h = [Line2D([], [], marker="s", ls="none", ms=8, color=col,
                markeredgecolor=col, label=sub) for _, sub, col in SIGNALS]
key_h = [
    Line2D([], [], marker="o", ls="none", ms=8, color="#3a4149",
           markeredgecolor="#3a4149", label="p < 0.05"),
    Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="white",
           color=GREY, markeredgecolor=GREY, label="not significant"),
]
leg = fig.legend(handles=arch_h + sig_h + key_h,
                 loc="lower center", bbox_to_anchor=(0.5, -0.10),
                 ncol=4, frameon=False, fontsize=9.5,
                 handletextpad=.5, columnspacing=1.8)
fig.text(0.5, -0.145,
         "circles = hidden state (n = 20 trained networks)   |   "
         "squares = raw signal (n = 25 reach draws)   |   8 mice held fixed",
         ha="center", fontsize=9, color="#5a646e")

fig.suptitle("How much does each rotation metric correlate with M1?",
             fontsize=14, y=1.0)

for ext in ("png", "svg"):
    p = OUT / f"report_metric_effect_sizes.{ext}"
    fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

# ---------------------------------------------------------------- stdout ---
print(f"\n{'='*86}")
print("effect sizes, 20 trained networks per architecture, 8 mice fixed")
print(f"{'='*86}")
print(f"  {'metric':14s}{'architecture':16s}{'mean r':>9}{'95% CI':>18}"
      f"{'p':>9}{'sig':>5}{'wilcox':>9}")
for mk in order:
    for lab, sub, _ in ARCH:
        rec = T[f"{mk}|{lab}"]
        m, h = rec["mean"], ci95(rec)
        mark = "*" if rec["p"] < ALPHA else ""
        print(f"  {mk:14s}{sub:16s}{m:+9.3f}   [{m-h:+.2f}, {m+h:+.2f}]"
              f"{rec['p']:9.4f}{mark:>5}{rec['wilcoxon_p']:9.4f}")

n_nom = sum(T[f'{mk}|{lab}']['p'] < ALPHA for mk, lab in cells)
print(f"\n  p < {ALPHA}: {n_nom}/{len(cells)}     * = significant (uncorrected)")

print(f"\n{'='*86}")
print("raw-signal baselines (25 reach draws)")
print(f"{'='*86}")
for mk in SIG_METRICS:
    print(f"  {mk}")
    for key, lab, _ in SIGNALS:
        rec = SIG[f"{mk}|{key}"]
        m, h = rec["mean"], ci95(rec)
        print(f"    {lab:20s}{m:+8.3f}   [{m-h:+.2f}, {m+h:+.2f}]"
              f"   p={rec['p']:.4f}{'  *' if rec['p'] < ALPHA else ''}")
    best = max(SIG[f"{mk}|{lab}"]["mean"] for lab, _, _ in ARCH)
    bsig = max(SIG[f"{mk}|{key}"]["mean"] for key, _, _ in SIGNALS)
    print(f"    -> best network {best:+.3f} exceeds best signal {bsig:+.3f} "
          f"by {best - bsig:+.3f}")
