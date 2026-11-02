"""
tangling_duration_figure.py
===========================
Why M271 had "the most tangling": in the true-reach window, per-mouse M1
tangling is a near-perfect function of how *variable* that mouse's reach
durations are -- not of how long they are, and not of anything neural.

Four panels:
    A  M1 tangling per mouse, true-reach window -> model window (paired, log)
    B  duration CV vs M1 tangling, true-reach window        (the artifact)
    C  duration CV vs M1 tangling, model window             (the control)
    D  reach-duration distributions per mouse, log x        (the cause)

Reads the two metric summaries plus df_reaches.json; recomputes nothing.
Mouse colours match qc_labeled_figures.py so the panels can sit beside the
correlation grids.

Outputs (figures_mouse_ephys/):
    report_tangling_duration.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python tangling_duration_figure.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
from reach_quality import keep_gids  # noqa: E402

MICE = ["49", "56", "58", "59", "97", "159", "164", "271"]
MCOL = {m: plt.cm.tab10(i % 10) for i, m in enumerate(MICE)}
FPS = 150.0
VARIANT = "keep"          # good reaches -- the set every current result uses
VLAB = "good reaches"

QC = json.load(open(HERE / "report_summary_qc.json"))["per_mouse"]
AL = json.load(open(HERE / "report_summary_aligned.json"))["per_mouse"]
DF = json.load(open(HERE / "df_reaches.json"))

# ---- per-mouse reach durations, restricted to the same reach set ------------
keep = set(keep_gids())
dur: dict[str, list[float]] = {}
for k in DF["index"]:
    m = str(DF["mouse"][k])
    if m not in MICE:
        continue
    if VARIANT == "keep" and DF["index"][k] not in keep:
        continue
    dur.setdefault(m, []).append((DF["reachEnd"][k] - DF["reachInit"][k]) / FPS)

cv = {m: st.pstdev(v) / st.mean(v) for m, v in dur.items()}
tang_true = {r["mouse"]: r["vals"]["tangling"]["m1_new"] for r in QC[VARIANT]}
tang_mod = {r["mouse"]: r["vals"]["tangling"]["m1_new"] for r in AL[VARIANT]}
present = [m for m in MICE if m in cv and m in tang_true and m in tang_mod]

fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
fig.suptitle(
    f"M1 tangling tracks reach-duration variability, not neural structure "
    f"({VLAB}, n={len(present)} mice)", fontsize=13, y=1.02)

# ---- A: paired shift -------------------------------------------------------
ax = axes[0]
for m in present:
    ax.plot([0, 1], [tang_true[m], tang_mod[m]], "-", color=MCOL[m], lw=1.4,
            alpha=.85, zorder=2)
    ax.scatter([0, 1], [tang_true[m], tang_mod[m]], s=46, color=MCOL[m],
               edgecolor="k", linewidth=.5, zorder=3)

# labels declutter: enforce a minimum separation in log space, bottom-up
MIN_SEP = 0.075   # decades
lab_y: dict[str, float] = {}
prev = None
for m in sorted(present, key=lambda m: tang_true[m]):
    y = np.log10(tang_true[m])
    if prev is not None and y - prev < MIN_SEP:
        y = prev + MIN_SEP
    lab_y[m] = y
    prev = y
for m in present:
    ax.annotate(f"M{m}", (0, 10 ** lab_y[m]), textcoords="offset points",
                xytext=(-9, 0), ha="right", va="center", fontsize=8,
                color=MCOL[m])
ax.set_yscale("log")
ax.set_xticks([0, 1])
ax.set_xticklabels(["true reach\n[reachInit, reachEnd]", "model window\n[onset, onset+1/3 s]"],
                   fontsize=9)
ax.set_xlim(-0.42, 1.22)
ax.set_ylabel("M1 tangling (log)")
ax.set_title("A  Matching the windows collapses\nthe M271 outlier", fontsize=10.5, loc="left")
ax.grid(alpha=.3, axis="y")

# ---- B / C: CV vs tangling, both windows -----------------------------------
for ax, tang, wlab, letter in ((axes[1], tang_true, "true-reach window", "B"),
                               (axes[2], tang_mod, "model window", "C")):
    x = np.array([cv[m] for m in present])
    y = np.array([tang[m] for m in present])
    r_, p_ = pearsonr(x, y)
    rho, prho = spearmanr(x, y)
    # M271 is the leverage point; the rank test without it is the honest one
    rest = [m for m in present if m != "271"]
    rho2, prho2 = spearmanr([cv[m] for m in rest], [tang[m] for m in rest])
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, "--", color="#999999", lw=1.1, zorder=1)
    for m in present:
        ax.scatter(cv[m], tang[m], s=64, color=MCOL[m], edgecolor="k",
                   linewidth=.5, zorder=3)
        ax.annotate(f"M{m}", (cv[m], tang[m]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color=MCOL[m])
    ax.set_xlabel("reach-duration CV (SD / mean)")
    ax.set_ylabel("M1 tangling")
    ax.set_title(f"{letter}  {wlab}\nr={r_:+.2f} (p={p_:.3f}), "
                 f"$\\rho$={rho:+.2f} (p={prho:.3f})\n"
                 f"without M271:  $\\rho$={rho2:+.2f} (p={prho2:.3f})",
                 fontsize=10.5, loc="left")
    ax.grid(alpha=.3)

# ---- D: duration distributions --------------------------------------------
ax = axes[3]
order = sorted(present, key=lambda m: st.median(dur[m]))
for i, m in enumerate(order):
    v = np.array(dur[m])
    ax.scatter(v, np.full_like(v, i) + np.random.uniform(-.16, .16, v.size),
               s=13, color=MCOL[m], alpha=.65, edgecolor="none")
    ax.plot([st.median(v)], [i], "|", ms=20, mew=2.4, color="k", zorder=4)
ax.axvline(1 / 3, color="#b03030", ls="--", lw=1.2)
ax.annotate("model window\n1/3 s", (1 / 3, len(order) - .3), color="#b03030",
            fontsize=8, ha="center", va="bottom")
ax.set_xscale("log")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"M{m}" for m in order], fontsize=9)
ax.set_xlabel("reach duration (s, log)")
longest = max(((t, m) for m in present for t in dur[m]))
ax.set_title(f"D  Reach durations — M271's tail reaches {longest[0]:.1f} s\n"
             f"(black bar = median)", fontsize=10.5, loc="left")
ax.grid(alpha=.3, axis="x")

fig.tight_layout()
for ext in ("png", "svg"):
    p = OUT / f"report_tangling_duration.{ext}"
    fig.savefig(p, dpi=170 if ext == "png" else None, bbox_inches="tight")
    print(f"Saved {p.name}")

# ---- the numbers behind the panels, for the write-up -----------------------
print(f"\nper-mouse, {VLAB}:")
print(f"  {'mouse':7s}{'n':>4}{'med dur':>9}{'CV':>7}{'M1 tang (true)':>16}{'(model)':>10}")
for m in present:
    print(f"  M{m:6s}{len(dur[m]):4d}{st.median(dur[m]):9.3f}{cv[m]:7.2f}"
          f"{tang_true[m]:16,.0f}{tang_mod[m]:10,.0f}")
for tag, tang in (("true-reach", tang_true), ("model    ", tang_mod)):
    x = [cv[m] for m in present]
    y = [tang[m] for m in present]
    print(f"  CV vs tangling [{tag}]: r={pearsonr(x, y)[0]:+.2f} "
          f"p={pearsonr(x, y)[1]:.3f}")
