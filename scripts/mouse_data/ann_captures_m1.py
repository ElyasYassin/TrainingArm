"""
ann_captures_m1.py
=================
Defensible version of "our ANNs capture empirical M1 rotational structure".

Instead of a 2-vs-2 t-test (underpowered, circular), test whether ANN rotation
metrics predict M1's, on the metrics that actually have power:

  A. Between-animal: per-mouse Pearson/Spearman (n=8), M1 vs ANN.
  B. Within-structure: chunk-level LINEAR MIXED MODEL  M1 ~ ANN + (1|mouse),
     which uses the ~38 reach-chunks as data points but adds a random intercept
     per mouse so nested chunks don't inflate significance (pseudoreplication).
     Reported next to the naive pooled correlation to show the correction.

Metrics: R2_skew, Complex-eig, Antisymmetry.  ANNs: MLP, RNN.

Run:  cd scripts/mouse_data && conda run -n myosuite python ann_captures_m1.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"
C = {"mlp": "#ff7f0e", "rnn": "#1f77b4"}
METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"), ("antisym", "Antisymmetry")]

rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
chunks = pickle.load(open(HERE / "chunk_metrics.pkl", "rb"))


def permouse(mkey, ann):
    m1 = np.array([r["vals"][mkey]["m1_new"] for r in rows], float)
    a = np.array([r["vals"][mkey][ann] for r in rows], float)
    ok = np.isfinite(m1) & np.isfinite(a)
    return pearsonr(a[ok], m1[ok]), spearmanr(a[ok], m1[ok]), ok.sum()


def mixed(mkey, ann):
    df = pd.DataFrame({
        "m1": [c["vals"][mkey]["m1_new"] for c in chunks],
        "ann": [c["vals"][mkey][ann] for c in chunks],
        "mouse": [c["mouse"] for c in chunks]})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    naive = pearsonr(df["ann"], df["m1"])
    md = smf.mixedlm("m1 ~ ann", df, groups=df["mouse"]).fit(method="lbfgs")
    return dict(beta=md.params["ann"], p=md.pvalues["ann"],
                intercept=md.params["Intercept"], naive_r=naive[0], naive_p=naive[1],
                n=len(df), n_mice=df["mouse"].nunique(), df=df, md=md)


print(f"{'metric':<13}{'ANN':<5}| {'per-mouse r (p)':<20}{'rho (p)':<16}| "
      f"{'chunk naive r (p)':<20}{'mixed beta (p) [n]':<24}")
results = {}
for mkey, mlab in METRICS:
    for ann in ("mlp", "rnn"):
        (r, p), (rho, ps), n = permouse(mkey, ann)
        mx = mixed(mkey, ann)
        results[(mkey, ann)] = mx
        print(f"{mlab:<13}{ann.upper():<5}| r={r:+.2f} (p={p:.3f})     "
              f"rho={rho:+.2f} (p={ps:.3f}) | "
              f"r={mx['naive_r']:+.2f} (p={mx['naive_p']:.3f})     "
              f"beta p={mx['p']:.3f}  n={mx['n']}/{mx['n_mice']}mice")

# ── publication figure: chunk scatter + mixed fit ────────────────────────────
np.random.seed(0)
plt.rcParams.update({"font.family": "sans-serif", "svg.fonttype": "none"})
LET = [["A", "B"], ["C", "D"]]
fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.2), constrained_layout=True)
for i, (mkey, mlab) in enumerate([("r2_skew", "R2_skew"), ("eigscore", "Complex-eig")]):
    for j, ann in enumerate(("mlp", "rnn")):
        ax = axes[i, j]; mx = results[(mkey, ann)]; df = mx["df"]
        mice = sorted(df["mouse"].unique(), key=int)
        cm = {m: plt.cm.tab10(k % 10) for k, m in enumerate(mice)}
        ax.scatter(df["ann"], df["m1"], c=[cm[m] for m in df["mouse"]], s=28, alpha=0.85,
                   edgecolor="white", linewidth=0.4, zorder=3)
        xs = np.array([df["ann"].min(), df["ann"].max()])
        col = C[ann] if mx["p"] < 0.05 else "0.55"
        ax.plot(xs, mx["intercept"] + mx["beta"] * xs, color=col, lw=2.2, zorder=4)
        star = "*" if mx["p"] < 0.05 else ""
        ax.text(0.95, 0.06, f"p = {mx['p']:.3f}{star}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=11, color=col, fontweight="bold" if star else "normal")
        ax.text(-0.02, 1.06, LET[i][j], transform=ax.transAxes, ha="right", va="top",
                fontsize=15, fontweight="bold")
        if i == 0:
            ax.set_title(ann.upper(), fontsize=13, fontweight="bold", color=C[ann], pad=8)
        ax.set_xlabel(f"{ann.upper()} {mlab}", fontsize=10)
        ax.set_ylabel(f"M1 {mlab}", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
for ext in ("png", "svg"):
    out = OUT / f"paper_ann_captures_m1.{ext}"
    plt.savefig(out, dpi=300, bbox_inches="tight"); print(f"Saved {out}")
plt.close(fig)
