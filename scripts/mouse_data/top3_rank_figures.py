"""
top3_rank_figures.py
====================
Ranking profiles restricted to the three mice whose placement is closest to M1.

"Closest" = smallest mean |rank gap| RELATIVE TO THAT MOUSE'S OWN CHANCE LEVEL
(mouse_consistency.py), because a raw gap would simply select mice M1 puts in
the middle, which are harder to misplace.

READ THE SELECTION WARNING. These three mice were chosen BECAUSE they fit best.
Any correlation computed on them is guaranteed to look good and means nothing --
n=3 cannot support a statistic in any case. The figure is for inspection of
whether the agreement looks like a shared ordering or like three points that
happened to land, not for testing.

Ranks are computed over ALL EIGHT mice and then the three are displayed, so a
mouse's y position still means "where it sits among the whole cohort". Re-ranking
within the selected three would destroy that.

The two estimators disagree about which three mice qualify, so both are drawn:
    report     M56, M97, M159   (3 metrics, 60 networks)
    per-reach  M164, M59, M271  (5 metrics, 80 networks)

Outputs:
    figures_mouse_ephys/top3_ranking_{estimator}.png

Run:  cd scripts/mouse_data && conda run -n myosuite python top3_rank_figures.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
NTOP = 3
M1COL = "#111111"

REPORT_ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
               ("pure_rnn", "vanilla RNN", "#8c6bb1"),
               ("mlp", "feedforward", "#d1660d")]
REPORT_MET = [("r2_skew", "R2_skew"), ("tangling", "Tangling"),
              ("circ", "Circulation")]
REACH_ARCH = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRUlin", "#4fa3d1"),
              ("pure_rnn", "pureRNN", "#8c6bb1"), ("mlp", "MLP", "#d1660d")]
REACH_MET = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
             ("antisym", "Antisymmetry"), ("circ", "Circulation"),
             ("tangling", "Tangling")]


def load_report():
    draws = pickle.load(open(HERE / "granularity_full.pkl", "rb"))["per-mouse"]["draws"]
    mice = sorted({m for d in draws for m in d}, key=int)
    keys = [mk for mk, _ in REPORT_MET]
    avg = {}
    for m in mice:
        pres = [d[m] for d in draws if m in d]
        avg[m] = {s: {k: float(np.nanmean([p[s][k] for p in pres if k in p[s]]))
                      for k in keys} for s in pres[0]}

    def get(sysk, mk):
        return np.array([avg[m][sysk][mk] for m in mice], float)
    return mice, REPORT_MET, REPORT_ARCH, get


def load_reach():
    d = json.load(open(HERE / "permouse_from_reaches.json"))
    mice = d["mice"]

    def get(sysk, mk):
        return np.array([d["levels"][m][sysk][mk]["median"] for m in mice], float)
    return mice, REACH_MET, REACH_ARCH, get


def figure(name, label, mice, metrics, arches, get, top_idx, ratios):
    sel = [mice[i] for i in top_idx]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.9 * len(metrics), 4.9),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for c, (mk, mlab) in enumerate(metrics):
        ax = axes[c]
        m1r = rankdata(get("m1", mk))                 # over all 8 mice
        # order the three by M1 rank
        loc = sorted(top_idx, key=lambda i: m1r[i])
        x = np.arange(len(loc))
        ax.plot(x, [m1r[i] for i in loc], "-o", color=M1COL, lw=2.8, ms=10,
                zorder=6, label="M1")
        for a, (tag, alab, col) in enumerate(arches):
            R = np.array([rankdata(get(f"{tag}|{s}", mk)) for s in SEEDS])
            mu, sd = R.mean(0), R.std(0)
            ax.errorbar(x + (a - (len(arches) - 1) / 2) * .08,
                        [mu[i] for i in loc], yerr=[sd[i] for i in loc],
                        fmt="-o", color=col, lw=1.4, ms=6, alpha=.9, capsize=2.5,
                        zorder=3, label=alab)
        ax.set_xticks(x)
        ax.set_xticklabels([f"M{mice[i]}" for i in loc], fontsize=10)
        ax.set_ylim(0, len(mice) + 1)
        ax.set_title(mlab, fontsize=11)
        ax.grid(alpha=.25, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
        if c == 0:
            ax.set_ylabel(f"rank among all {len(mice)} mice (1 = lowest)", fontsize=9.5)
            ax.legend(fontsize=8, frameon=False, loc="upper left")
    sub = " · ".join(f"M{mice[i]} ({ratios[i]:.2f})" for i in top_idx)
    fig.suptitle(f"The {NTOP} mice closest to M1 — {label}\n"
                 f"selected by gap/chance ratio: {sub}  ·  "
                 "ranks computed over all mice, then these three shown\n"
                 "SELECTED FOR FITTING BEST — no statistic on three chosen points "
                 "is interpretable", fontsize=12)
    plt.tight_layout()
    stem = f"top3_ranking_{name}"
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg   mice: {', '.join('M' + m for m in sel)}")


def main():
    cons = json.load(open(HERE / "mouse_consistency.json"))
    for name, loader, label in (
            ("report", load_report, "report estimator (3 metrics x 60 networks)"),
            ("reach", load_reach, "per-reach estimator (5 metrics x 80 networks)")):
        mice, metrics, arches, get = loader()
        r = cons[name]
        assert r["mice"] == mice, "mouse order mismatch"
        ratios = np.array(r["obs"]) / np.array(r["null_mean"])
        top_idx = list(np.argsort(ratios)[:NTOP])
        figure(name, label, mice, metrics, arches, get, top_idx, ratios)


if __name__ == "__main__":
    main()
