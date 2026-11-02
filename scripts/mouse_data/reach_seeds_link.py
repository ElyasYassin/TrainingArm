"""
reach_seeds_link.py
===================
The within-mouse per-reach comparison, redone SEED BY SEED.

Everything in reach_all_metrics.py / arch_link_reach_corr.py used one trained
network per architecture (the v2 checkpoints). That makes the conclusion hostage
to those four particular networks: a null could be this checkpoint's null, and a
positive could be this checkpoint's luck. traj_seeds.pkl holds 20 independently
trained networks per architecture, so every correlation can be recomputed 20
times and the SPREAD ACROSS SEEDS reported instead of a single number.

For each of the 80 networks (4 architectures x 20 seeds):
    per-reach metrics (all five, single-reach dynamics fits for the jPCA three)
    within-mouse Spearman against M1, and against the kinematics
    Stouffer Z over mice

Then, per metric x architecture, the distribution over the 20 seeds: how many
seeds land significant, the median Z, and how many agree in sign. A real effect
should be present in most seeds. An effect in 1-3 of 20 is what noise looks like
when the same 6 mice are re-tested 20 times -- note the seeds are NOT independent
tests, they share the mice and the M1 values, so 20 seeds is 20 looks at one
experiment, not 20 experiments.

Outputs:
    reach_seeds_link.json
    figures_mouse_ephys/reach_seeds_link_{m1,kin}.png   per-seed strips

Run:  cd scripts/mouse_data && conda run -n myosuite python reach_seeds_link.py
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
from scipy.stats import spearmanr, norm

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import METRICS, reach_metrics, MIN_REACHES, MIN_PAIRS  # noqa: E402
from reach_quality import keep_gids                                          # noqa: E402
from m1_link_common import OUT as FIGDIR                                     # noqa: E402

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
REFS = [("m1", "M1"), ("kin", "kin")]
OUT = HERE / "reach_seeds_link.json"


def load_refs():
    """M1 and kin per-reach metrics, plus the gid list, from the cached run."""
    d = json.load(open(HERE / "reach_all_metrics.json"))
    return d["points"]


def seed_points(sd, gids, mice, tag, seed):
    key = f"{tag}|{seed}"
    out = {}
    for m in mice:
        vals = [reach_metrics(np.asarray(sd[m][g][key], float)) for g in gids[m]]
        out[m] = {mk: np.array([v[mk] for v in vals], float) for mk, _ in METRICS}
    return out


def within_mouse_Z(pts, ref_pts, mice, mk):
    zs, rhos = [], []
    for m in mice:
        x = np.asarray(ref_pts[m][mk], float)
        y = np.asarray(pts[m][mk], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < MIN_PAIRS:
            continue
        rho = spearmanr(x[ok], y[ok]).correlation
        if not np.isfinite(rho):
            continue
        zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(int(ok.sum()) - 3))
        rhos.append(float(rho))
    if not zs:
        return None
    Z = float(np.sum(zs) / np.sqrt(len(zs)))
    return dict(Z=Z, p=float(2 * norm.sf(abs(Z))),
                median_rho=float(np.median(rhos)),
                n_pos=int(sum(r > 0 for r in rhos)), n_mice=len(rhos))


def strip_figure(res, ref, rlab):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.5 * len(METRICS), 4.6),
                             sharey=True)
    for i, (mk, mlab) in enumerate(METRICS):
        ax = axes[i]
        for j, (tag, alab) in enumerate(ARCHS):
            zs = [res[f"{ref}|{mk}|{tag}|{s}"]["Z"] for s in SEEDS
                  if f"{ref}|{mk}|{tag}|{s}" in res]
            ps = [res[f"{ref}|{mk}|{tag}|{s}"]["p"] for s in SEEDS
                  if f"{ref}|{mk}|{tag}|{s}" in res]
            x = np.full(len(zs), j) + np.random.default_rng(0).uniform(-.16, .16, len(zs))
            sig = np.array(ps) < 0.05
            ax.scatter(x[~sig], np.array(zs)[~sig], s=26, color="#9aa4ae", lw=0, zorder=3)
            ax.scatter(x[sig], np.array(zs)[sig], s=34, color="#b4436c", lw=0, zorder=4)
            ax.plot([j - .3, j + .3], [np.median(zs)] * 2, color="#222222", lw=2, zorder=5)
            ax.text(j, 9.2, f"{int(sig.sum())}/{len(zs)}", ha="center", fontsize=7.5,
                    color="#b4436c" if sig.sum() else "#777777")
        ax.axhline(0, color="#444444", lw=1)
        for yy in (-1.96, 1.96):
            ax.axhline(yy, color="#888888", lw=.9, ls="--")
        ax.set_xticks(range(len(ARCHS)))
        ax.set_xticklabels([a for _, a in ARCHS], fontsize=8)
        ax.set_title(mlab, fontsize=10)
        ax.set_ylim(-10, 10)
        ax.tick_params(labelsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--", axis="y")
    axes[0].set_ylabel(f"Stouffer Z over mice — model vs {rlab}", fontsize=9)
    fig.suptitle(f"Every seed separately — within-mouse per-reach agreement with {rlab}\n"
                 "one dot per trained network (20 per architecture) · bar = median · "
                 "pink = that seed reaches p < 0.05 · dashed = +/-1.96", fontsize=12)
    plt.tight_layout()
    stem = f"reach_seeds_link_{ref}"
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def main():
    ref_pts = load_refs()
    mice = sorted(ref_pts, key=int)
    print(f"reference set: {len(mice)} mice, "
          f"{sum(len(ref_pts[m]['m1']['circ']) for m in mice)} reaches")

    print("loading traj_seeds.pkl (1.6 GB) ...")
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    gids = {m: sorted(g for g in sd[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    for m in mice:
        assert len(gids[m]) == len(ref_pts[m]["m1"]["circ"]), f"gid mismatch M{m}"
    print("gid order matches the cached M1/kin values\n")

    res = {}
    for tag, alab in ARCHS:
        for si, s in enumerate(SEEDS):
            pts = seed_points(sd, gids, mice, tag, s)
            for ref, _ in REFS:
                for mk, _ in METRICS:
                    r = within_mouse_Z(pts, {m: ref_pts[m][ref] for m in mice}, mice, mk)
                    if r:
                        res[f"{ref}|{mk}|{tag}|{s}"] = r
            print(f"   {alab:<8s} seed {s:<5} done ({si+1}/{len(SEEDS)})")

    for ref, rlab in REFS:
        print(f"\n{'='*84}\nPER-SEED SUMMARY — model vs {rlab} "
              f"(within mouse, per reach)\n{'='*84}")
        print(f"  {'metric':13s}{'arch':9s}{'sig seeds':>11}{'med Z':>8}"
              f"{'Z range':>17}{'same sign':>11}")
        for mk, mlab in METRICS:
            for tag, alab in ARCHS:
                rows = [res[f"{ref}|{mk}|{tag}|{s}"] for s in SEEDS
                        if f"{ref}|{mk}|{tag}|{s}" in res]
                if not rows:
                    continue
                zs = np.array([r["Z"] for r in rows])
                ps = np.array([r["p"] for r in rows])
                pos = int((zs > 0).sum())
                print(f"  {mlab:13s}{alab:9s}{int((ps<.05).sum()):>6}/{len(zs):<4}"
                      f"{np.median(zs):>+8.2f}"
                      f"   [{zs.min():+6.2f},{zs.max():+6.2f}]"
                      f"{max(pos, len(zs)-pos):>8}/{len(zs)}")

    for ref, rlab in REFS:
        strip_figure(res, ref, rlab)
    json.dump({"seeds": SEEDS, "mice": mice,
               "cells": {k: v for k, v in res.items()}}, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
