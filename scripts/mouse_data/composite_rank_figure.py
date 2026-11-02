"""
composite_rank_figure.py
========================
Every seed ranked by its composite M1 score, with the three metrics that make it
up shown alongside.

The composite is a convenience summary, not a quantity from the pipeline: for one
trained network, correlate its R2_skew / Tangling / Circulation against M1's
across the 8 mice (averaged per-mouse estimator), then average the three r values.

It is plotted WITH its components because the components are what matter: across
the 20 seeds the three metrics do not correlate with each other (mean off-diagonal
r = -0.10, +0.17, -0.06), so the composite is not measuring a coherent underlying
"M1-likeness". A seed can rank high on it while one of its three metrics is
strongly negative. The figure makes that visible rather than hiding it behind a
single number.

The right-hand label gives each seed's test-MSE rank, so accuracy and M1
similarity can be read off together.

Outputs:
    figures_mouse_ephys/report_composite_rank.png / .svg
    composite_rank.json

Run:  cd scripts/mouse_data && python composite_rank_figure.py
"""
from __future__ import annotations
import json, pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import pearsonr

HERE = Path(".")
OUTD = Path("figures_mouse_ephys"); OUTD.mkdir(exist_ok=True)
d = json.load(open("arch_seeds.json")); SEEDS = d["seeds"]; TR = d["results"]
ARCH = [("gru_linear","GRU + linear"),("pure_rnn","vanilla RNN"),("mlp","feedforward")]
METRICS = [("r2_skew","R2_skew","#4f6d9e"),("tangling","Tangling","#0d7a62"),
           ("circ","Circulation","#b06a2c")]
draws = pickle.load(open("granularity_full.pkl","rb"))["per-mouse"]["draws"]
ms = sorted({m for dd in draws for m in dd}, key=int)
avg = {m:{s:{mk:float(np.nanmean([dd[m][s][mk] for dd in draws if m in dd]))
             for mk,_,_ in METRICS} for s in draws[0][m]} for m in ms}

def r_of(tag, seed, mk):
    k=f"{tag}|{seed}"
    x=np.array([avg[m][k][mk] for m in ms]); y=np.array([avg[m]["m1"][mk] for m in ms])
    g=np.isfinite(x)&np.isfinite(y)
    return pearsonr(x[g],y[g])[0] if g.sum()>=4 and np.ptp(x[g])>0 else np.nan

fig, axs = plt.subplots(1, 3, figsize=(16.5, 7.6), squeeze=False)
out = {}
for j,(tag,lab) in enumerate(ARCH):
    ax = axs[0][j]
    vals = {s: {mk: r_of(tag,s,mk) for mk,_,_ in METRICS} for s in SEEDS}
    comp = {s: float(np.nanmean(list(vals[s].values()))) for s in SEEDS}
    test = {s: TR[tag][str(s)]["test"] for s in SEEDS}
    trank = {s:i+1 for i,s in enumerate(sorted(SEEDS,key=lambda s:test[s]))}
    order = sorted(SEEDS, key=lambda s: comp[s], reverse=True)
    out[lab] = {str(s): {"composite": comp[s], "test_rank": trank[s],
                         **{mk: vals[s][mk] for mk,_,_ in METRICS}} for s in SEEDS}
    for i,s in enumerate(order):
        ax.plot([0, comp[s]], [i, i], "-", color="#c9cfd6", lw=1.0, zorder=1)
        for mk,ml,col in METRICS:
            ax.scatter(vals[s][mk], i, s=34, color=col, alpha=.9, zorder=3,
                       edgecolor="white", linewidth=.4)
        ax.scatter(comp[s], i, s=78, marker="D", color="#1b1f24", zorder=4,
                   edgecolor="white", linewidth=.8)
        ax.annotate(f"#{trank[s]}", (1.02, i), xycoords=("axes fraction","data"),
                    fontsize=7.2, color="#6b737d", va="center")
    ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"seed {s}" for s in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-1.0, 1.0)
    ax.grid(alpha=.22, axis="x"); ax.set_axisbelow(True)
    for sp in ("top","right","left"): ax.spines[sp].set_visible(False)
    ax.set_title(f"{lab}\nranked by composite M1 score", fontsize=11.5, loc="left")
    ax.set_xlabel("r vs M1 across 8 mice", fontsize=9.5)
    rc = pearsonr([comp[s] for s in SEEDS],[test[s] for s in SEEDS])
    ax.annotate(f"composite vs test MSE:  r={rc[0]:+.2f}, p={rc[1]:.2f}",
                (0.02,-0.105), xycoords="axes fraction", fontsize=8.4,
                color="#6b737d")

h=[Line2D([],[],marker="o",ls="none",ms=7,color=c,markeredgecolor=c,label=ml)
   for _,ml,c in METRICS]
h+=[Line2D([],[],marker="D",ls="none",ms=8,color="#1b1f24",
           markeredgecolor="#1b1f24",label="composite (mean of the three)")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5,-0.035),
           ncol=4, frameon=False, fontsize=9.5)
fig.text(0.5,-0.075,
  "#n at the right of each row = that seed's test-MSE rank (1 = most accurate).  "
  "The three metrics do not correlate with each other across seeds, so the "
  "composite is a convenience summary, not a latent 'M1-likeness'.",
  ha="center", fontsize=8.6, color="#5a646e")
fig.suptitle("Composite M1 score, every seed", fontsize=14, y=1.0)
fig.tight_layout()
for ext in ("png","svg"):
    fig.savefig(OUTD/f"report_composite_rank.{ext}",
                dpi=160 if ext=="png" else None, bbox_inches="tight")
    print(f"Saved report_composite_rank.{ext}")
json.dump(out, open("composite_rank.json","w"), indent=1)
print("Wrote composite_rank.json")
for lab,v in out.items():
    disc=[s for s,r in v.items() if min(r[mk] for mk,_,_ in METRICS)<0 and r["composite"]>0]
    print(f"  {lab:16s} seeds with a NEGATIVE metric but positive composite: "
          f"{len(disc)}/20  {sorted(disc, key=int)}")
