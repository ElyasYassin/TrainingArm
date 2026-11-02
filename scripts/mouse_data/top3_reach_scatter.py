"""
top3_reach_scatter.py
=====================
Reach-level correlation scatters (model vs M1, one point per reach, within one
mouse) for the three mice whose per-mouse RANK sits closest to M1.

This is the m1_permouse_scatter / reach_all_M<mouse> figure, restricted to the
selected mice and recomputed so that M164 is included -- reach_all_metrics.json
applies a >= 8 reach floor and drops it.

Note what is being crossed here: the three mice were selected on a PER-MOUSE
LEVEL criterion (their rank among the eight matches M1's), and this figure asks a
different question of them -- whether their individual reaches covary with M1
reach by reach. The two are unrelated: a mouse can sit at the right level while
its reach-to-reach variation is unrelated to M1's, and that is what the earlier
within-mouse analyses found for every mouse.

Selection warning still applies: these three were chosen for fitting best on the
level criterion, so nothing here is a test.

Systems: M1, kinematics, and the four v2 checkpoint networks (one per
architecture -- the 20-seed caches are not needed for a per-reach scatter).

Outputs:
    figures_mouse_ephys/top3_reach_scatter_M{mouse}.png
    top3_reach_scatter.json

Run:  cd scripts/mouse_data && conda run -n myosuite python top3_reach_scatter.py
      [--report]   use the report estimator's top three (M56, M97, M159)
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import METRICS, reach_metrics          # noqa: E402
from reach_quality import keep_gids                           # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL                # noqa: E402

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
TOP_REACH = ["164", "59", "271"]        # per-reach estimator's best three
TOP_REPORT = ["56", "97", "159"]        # report estimator's best three
MIN_FIT = 6
OUT = HERE / "top3_reach_scatter.json"


def per_reach(mice):
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    out = {}
    for m in mice:
        gids = sorted(g for g in v2[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {}))
        rec = {}
        for sysk in ["m1", "kin"] + [t for t, _ in ARCHS]:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            vals = [reach_metrics(np.asarray(src[g][key], float)) for g in gids]
            rec[sysk] = {mk: np.array([v[mk] for v in vals], float)
                         for mk, _ in METRICS}
        out[m] = rec
        print(f"   M{m:<5} {len(gids):>3} reaches")
    return out


def figure(pts, m, ref="m1"):
    fig, axes = plt.subplots(len(METRICS), len(ARCHS),
                             figsize=(3.2 * len(ARCHS), 2.8 * len(METRICS)),
                             squeeze=False)
    stats = {}
    for i, (mk, mlab) in enumerate(METRICS):
        x = pts[m][ref][mk]
        for j, (tag, alab) in enumerate(ARCHS):
            ax = axes[i][j]
            y = pts[m][tag][mk]
            ok = np.isfinite(x) & np.isfinite(y)
            n = int(ok.sum())
            ax.scatter(x[ok], y[ok], s=34, color=MCOL[m], alpha=.85, lw=0, zorder=3)
            ttl = f"{mlab} · {alab}"
            if n >= MIN_FIT:
                r, p = pearsonr(x[ok], y[ok])
                rho = spearmanr(x[ok], y[ok]).correlation
                b, a = np.polyfit(x[ok], y[ok], 1)
                xs = np.linspace(x[ok].min(), x[ok].max(), 2)
                ax.plot(xs, a + b * xs, color="#333", lw=1.3, zorder=4,
                        ls="-" if p < .05 else "--")
                ttl += (f"\nr={r:+.2f}{'*' if p < .05 else ''} · "
                        f"rho={rho:+.2f} · n={n}")
                stats[f"{mk}|{tag}"] = dict(r=float(r), p=float(p),
                                            rho=float(rho), n=n)
            else:
                ttl += f"\nn={n} — no fit"
            ax.set_title(ttl, fontsize=8.5,
                         fontweight="bold" if stats.get(f"{mk}|{tag}", {}).get("p", 1) < .05
                         else "normal")
            ax.set_xlabel(f"{ref.upper()} {mlab}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"model {mlab}", fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    n = int(np.isfinite(pts[m]["m1"]["circ"]).sum())
    fig.suptitle(f"M{m} — every reach, model vs {ref.upper()} · n={n} reaches\n"
                 "one point per reach · solid fit = p < 0.05 · "
                 "this mouse was selected on a per-mouse LEVEL criterion, "
                 "which says nothing about reach-to-reach covariation",
                 fontsize=12)
    plt.tight_layout()
    stem = f"top3_reach_scatter_M{m}"
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")
    return stats


def main():
    mice = TOP_REPORT if "--report" in sys.argv else TOP_REACH
    print(f"mice: {', '.join('M' + m for m in mice)}")
    pts = per_reach(mice)
    out = {}
    for m in mice:
        out[m] = figure(pts, m)
    print(f"\n{'mouse':7s}{'metric':13s}{'arch':9s}{'r':>8}{'p':>8}{'n':>5}")
    for m in mice:
        for k, v in out[m].items():
            mk, tag = k.split("|")
            star = "*" if v["p"] < .05 else " "
            print(f"M{m:<6}{mk:13s}{tag:9s}{v['r']:>+8.2f}{v['p']:>8.3f}{v['n']:>5}{star}")
    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
