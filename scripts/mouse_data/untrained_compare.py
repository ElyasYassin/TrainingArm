"""
untrained_compare.py
====================
Trained vs untrained networks vs M1 -- what does training add?

The untrained networks (build_untrained.py) are the trained ones at epoch 0:
same architecture, same initial weights, same kinematic input, never trained.
Whatever an untrained network shares with M1 cannot come from learning the
kinematics -> muscle map; it comes from the input and the architecture alone.

Two questions, each answered for trained and untrained side by side, on the
same 6 mice / 203 v2 reaches used by reach_seeds_link.py and best_seed_null.py:

  1  LEVEL. Per-reach values pooled over 20 seeds x all reaches: ratio of
     medians to M1, distributional overlap, TOST equivalence (+/-20%), using
     metric_equivalence.py's estimators. Does an untrained network already
     rotate as much as M1?

  2  COVARIATION. Within-mouse Spearman across reaches, Stouffer Z over mice,
     for every one of the 160 networks, against M1 and against the kinematics.
     Per metric x architecture: seeds significant out of 20, median Z. And the
     paired difference trained - untrained in each seed's Z.

Inputs (per-reach metric caches written by best_seed_null.py):
    best_seed_points.pkl            trained   (python best_seed_null.py)
    best_seed_points_untrained.pkl  untrained (python best_seed_null.py --set untrained)
    reach_all_metrics.json          M1 and kinematics per-reach values
Outputs:
    untrained_compare.json
    figures_mouse_ephys/untrained_compare.{png,svg}

Run:  cd scripts/mouse_data && conda run -n myosuite python untrained_compare.py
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
from scipy.stats import spearmanr, norm, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import METRICS                                  # noqa: E402
from metric_equivalence import overlap_coefficient, tost_log_ratio, SCALE_FREE  # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

ARCHS = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRUlin", "#4fa3d1"),
         ("pure_rnn", "pureRNN", "#8c6bb1"), ("mlp", "MLP", "#d1660d")]
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
SETS = [("trained", "best_seed_points.pkl"), ("untrained", "best_seed_points_untrained.pkl")]
MARGIN = 0.20
OUT = HERE / "untrained_compare.json"


def within_Z(ref_by_mouse, net_by_mouse, mice):
    zs = []
    for m in mice:
        x, y = ref_by_mouse[m], net_by_mouse[m]
        rho = spearmanr(x, y).correlation
        if not np.isfinite(rho):
            continue
        zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(len(x) - 3))
    return float(np.sum(zs) / np.sqrt(len(zs))) if zs else np.nan


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    pts = {s: pickle.load(open(HERE / f, "rb")) for s, f in SETS}
    rng = np.random.default_rng(0)
    print(f"{len(mice)} mice, {sum(len(ref[m]['m1']['circ']) for m in mice)} reaches, "
          f"{len(SEEDS)} seeds x {len(ARCHS)} architectures x {len(SETS)} sets\n")
    out = {"mice": mice, "seeds": SEEDS, "level": {}, "cov": {}, "paired": {}}

    # ---------------------------------------------------------------- 1 level
    print(f"{'=' * 86}\n1  LEVEL vs M1 (per-reach, pooled over seeds; EQ = TOST p < .05 "
          f"at +/-{MARGIN:.0%})\n{'=' * 86}")
    print(f"  {'metric':13s}{'arch':9s}{'M1':>9}{'trained':>10}{'ratio':>7}{'ovl':>6}"
          f"{'':4s}{'untrained':>10}{'ratio':>7}{'ovl':>6}")
    for mk, mlab in METRICS:
        a = np.concatenate([np.asarray(ref[m]["m1"][mk], float) for m in mice])
        for tag, alab, _ in ARCHS:
            row = []
            for sname, _ in SETS:
                b = np.concatenate([pts[sname][(m, tag, s)][mk] for m in mice for s in SEEDS])
                b = b[np.isfinite(b)]
                ratio, ci, p = tost_log_ratio(a, b, MARGIN, rng)
                ov = overlap_coefficient(a, b)
                eq = bool(p < .05 and mk in SCALE_FREE)
                out["level"][f"{mk}|{tag}|{sname}"] = dict(
                    m1_median=float(np.median(a)), median=float(np.median(b)),
                    ratio=ratio, ci=ci, overlap=ov, tost_p=p, equivalent=eq)
                row.append((np.median(b), ratio, ov, eq))
            (mt, rt, ot, et), (mu, ru, ou, eu) = row
            print(f"  {mlab:13s}{alab:9s}{np.median(a):9.3g}{mt:10.3g}{rt:7.2f}{ot:6.2f}"
                  f"{' EQ' if et else '   ':4s}{mu:10.3g}{ru:7.2f}{ou:6.2f}"
                  f"{' EQ' if eu else ''}")

    # ---------------------------------------------------------------- 2 covariation
    for rk, rlab in [("m1", "M1"), ("kin", "kinematics")]:
        print(f"\n{'=' * 86}\n2  COVARIATION vs {rlab} (within mouse, per reach; "
              f"sig = seeds with |Z| > 1.96 out of {len(SEEDS)})\n{'=' * 86}")
        print(f"  {'metric':13s}{'arch':9s}{'trained: sig':>13}{'med Z':>8}"
              f"{'untrained: sig':>16}{'med Z':>8}{'paired dZ':>11}{'Wilcoxon p':>12}")
        for mk, mlab in METRICS:
            refm = {m: np.asarray(ref[m][rk][mk], float) for m in mice}
            for tag, alab, _ in ARCHS:
                Z = {}
                for sname, _ in SETS:
                    Z[sname] = np.array([within_Z(refm, {m: pts[sname][(m, tag, s)][mk]
                                                         for m in mice}, mice) for s in SEEDS])
                    out["cov"][f"{rk}|{mk}|{tag}|{sname}"] = dict(
                        Z=Z[sname].tolist(), n_sig=int((np.abs(Z[sname]) > 1.96).sum()),
                        median_Z=float(np.median(Z[sname])))
                d = Z["trained"] - Z["untrained"]
                wp = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                out["paired"][f"{rk}|{mk}|{tag}"] = dict(median_dZ=float(np.median(d)),
                                                         wilcoxon_p=wp)
                print(f"  {mlab:13s}{alab:9s}"
                      f"{int((np.abs(Z['trained']) > 1.96).sum()):>8}/{len(SEEDS)}"
                      f"{np.median(Z['trained']):>+11.2f}"
                      f"{int((np.abs(Z['untrained']) > 1.96).sum()):>9}/{len(SEEDS)}"
                      f"{np.median(Z['untrained']):>+12.2f}"
                      f"{np.median(d):>+10.2f}{wp:>12.4f}")

    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")
    figure(out)


def figure(out):
    fig, axes = plt.subplots(3, len(METRICS), figsize=(3.4 * len(METRICS), 10.5))
    xs = np.arange(len(ARCHS))
    for i, (mk, mlab) in enumerate(METRICS):
        # row 0: level ratio to M1
        ax = axes[0, i]
        for j, (tag, alab, col) in enumerate(ARCHS):
            for sname, dx, face in [("trained", -.12, col), ("untrained", .12, "white")]:
                r = out["level"][f"{mk}|{tag}|{sname}"]
                ax.scatter(j + dx, r["ratio"], s=55, color=face, edgecolor=col, lw=1.6,
                           zorder=3)
                if r["equivalent"]:
                    ax.text(j + dx, r["ratio"], "EQ", fontsize=6, ha="center",
                            va="bottom", color="#1a7f4b")
        ax.axhline(1, color="#222222", lw=1)
        ax.axhspan(1 - MARGIN, 1 + MARGIN, color="#e8f3ec", zorder=0)
        if mk == "tangling":
            ax.set_yscale("log")
        ax.set_title(mlab, fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels([a for _, a, _ in ARCHS], fontsize=7.5)
        if i == 0:
            ax.set_ylabel("level: median(model) / median(M1)\n"
                          "filled = trained · open = untrained", fontsize=8.5)
        # rows 1-2: per-seed Z vs M1 and vs kin
        for r_i, (rk, rlab) in enumerate([("m1", "M1"), ("kin", "kinematics")], start=1):
            ax = axes[r_i, i]
            for j, (tag, alab, col) in enumerate(ARCHS):
                for sname, dx, face in [("trained", -.15, col), ("untrained", .15, "white")]:
                    z = np.array(out["cov"][f"{rk}|{mk}|{tag}|{sname}"]["Z"])
                    jit = np.random.default_rng(j).uniform(-.06, .06, z.size)
                    ax.scatter(j + dx + jit, z, s=14, color=face, edgecolor=col, lw=.9,
                               zorder=3)
                    ax.plot([j + dx - .09, j + dx + .09], [np.median(z)] * 2,
                            color="#222222", lw=1.8, zorder=4)
            ax.axhline(0, color="#444444", lw=1)
            for yy in (-1.96, 1.96):
                ax.axhline(yy, color="#999999", lw=.8, ls="--")
            ax.set_xticks(xs)
            ax.set_xticklabels([a for _, a, _ in ARCHS], fontsize=7.5)
            if i == 0:
                ax.set_ylabel(f"per-seed Z vs {rlab}\n(within mouse, per reach)",
                              fontsize=8.5)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=.2, ls="--", axis="y")
    fig.suptitle("What does training add?  trained (filled) vs untrained (open, same "
                 "initial weights) · 20 seeds per architecture\n"
                 "top: level relative to M1 (green band = ±20% equivalence margin) · "
                 "middle: covariation with M1 · bottom: covariation with the kinematics",
                 fontsize=11.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"untrained_compare.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved untrained_compare.png/.svg")


if __name__ == "__main__":
    main()
