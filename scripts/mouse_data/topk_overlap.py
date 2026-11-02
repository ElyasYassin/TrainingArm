"""
topk_overlap.py
===============
Reach-level rank agreement on the v2-filtered set: are the top reaches in M1
also the top reaches in a network?

This is a deliberately weaker test than a correlation. A correlation asks
whether the whole ordering lines up; this asks only whether the EXTREMES
coincide -- if M1's most rotational reaches are among the model's most
rotational reaches, that is evidence even when the middle of the distribution
is noise.

Method, per mouse x metric x architecture:
    k        = max(3, round(FRAC * n)), the size of the top (or bottom) set
    observed = |top_k(M1) & top_k(model)|
    expected = k^2 / n under independence
    p        = hypergeometric survival, P(overlap >= observed)

Ranking happens WITHIN a mouse, so mouse identity cannot create overlap. The
per-mouse p values are then combined across mice with Fisher's method, and the
totals (sum observed vs sum expected) are reported for each cell.

Both tails are run: TOP (most rotational / most tangled) and BOTTOM, because
"these are the low ones in both" is the same claim mirrored.

Input is reach_all_metrics.json -- the v2 keep set, all five metrics, M1 plus
the four architectures plus kinematics, on matched reaches.

Outputs:
    topk_overlap.json
    figures_mouse_ephys/topk_overlap.png

Run:  cd scripts/mouse_data && conda run -n myosuite python topk_overlap.py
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
from scipy.stats import hypergeom, chi2

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import ARCHS, METRICS                   # noqa: E402
from reach_quality import keep_gids                            # noqa: E402
from m1_link_common import OUT as FIGDIR                       # noqa: E402

FRAC = 0.25
MIN_K = 3
REFS = [("m1", "M1"), ("kin", "kin")]
OUT = HERE / "topk_overlap.json"


def gids_by_mouse():
    """Regenerate the exact gid order reach_all_metrics.load() used."""
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    return {m: sorted(g for g in v2[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in v2}


def tail_idx(v, k, top):
    """Indices of the k largest (top) or k smallest values, NaNs excluded."""
    ok = np.where(np.isfinite(v))[0]
    order = ok[np.argsort(v[ok])]
    return set(order[-k:] if top else order[:k])


def cell(points, gids, mice, mk, tag, ref, top):
    rows, obs_tot, exp_tot, ps = [], 0, 0.0, []
    hits = []
    for m in mice:
        x = np.asarray(points[m][ref][mk], float)
        y = np.asarray(points[m][tag][mk], float)
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        if n < 4 * MIN_K:
            continue
        k = max(MIN_K, int(round(FRAC * n)))
        a, b = tail_idx(np.where(ok, x, np.nan), k, top), tail_idx(np.where(ok, y, np.nan), k, top)
        inter = a & b
        o = len(inter)
        e = k * k / n
        p = float(hypergeom.sf(o - 1, n, k, k))
        rows.append(dict(mouse=m, n=n, k=k, observed=o, expected=float(e), p=p,
                         gids=[int(gids[m][i]) for i in sorted(inter)]))
        hits += [int(gids[m][i]) for i in sorted(inter)]
        obs_tot += o
        exp_tot += e
        ps.append(p)
    if not rows:
        return None
    chi = -2 * np.sum(np.log(np.clip(ps, 1e-300, 1)))
    p_fisher = float(chi2.sf(chi, 2 * len(ps)))
    return dict(per_mouse=rows, observed=int(obs_tot), expected=float(exp_tot),
                ratio=float(obs_tot / exp_tot) if exp_tot > 0 else np.nan,
                p_fisher=p_fisher, n_mice=len(rows), gids=hits)


def main():
    d = json.load(open(HERE / "reach_all_metrics.json"))
    points = d["points"]
    mice = sorted(points, key=int)
    gids = gids_by_mouse()
    print(f"v2 keep set: {len(mice)} mice, "
          f"{sum(len(points[m]['m1']['circ']) for m in mice)} reaches · "
          f"top/bottom {int(FRAC*100)}% per mouse\n")

    res = {}
    for ref, rlab in REFS:
        for top in (True, False):
            tail = "top" if top else "bottom"
            print(f"{'='*80}\n{tail.upper()} {int(FRAC*100)}% of reaches — "
                  f"overlap between {rlab} and each architecture\n{'='*80}")
            print(f"  {'metric':13s}{'arch':9s}{'obs':>5}{'exp':>7}{'ratio':>7}"
                  f"{'p(Fisher)':>11}")
            for mk, mlab in METRICS:
                for tag, alab in ARCHS:
                    c = cell(points, gids, mice, mk, tag, ref, top)
                    if not c:
                        continue
                    res[f"{ref}|{tail}|{mk}|{tag}"] = c
                    star = "*" if c["p_fisher"] < 0.05 else " "
                    print(f"  {mlab:13s}{alab:9s}{c['observed']:>5}"
                          f"{c['expected']:>7.1f}{c['ratio']:>7.2f}"
                          f"{c['p_fisher']:>11.3f}{star}")
            print()

    # figure: observed/expected ratio, metrics x arch, one panel per tail x ref
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for r, (ref, rlab) in enumerate(REFS):
        for c_, top in enumerate((True, False)):
            tail = "top" if top else "bottom"
            ax = axes[r][c_]
            M = np.full((len(METRICS), len(ARCHS)), np.nan)
            P = np.ones_like(M)
            for i, (mk, _) in enumerate(METRICS):
                for j, (tag, _) in enumerate(ARCHS):
                    c = res.get(f"{ref}|{tail}|{mk}|{tag}")
                    if c:
                        M[i, j], P[i, j] = c["ratio"], c["p_fisher"]
            im = ax.imshow(M, cmap="RdBu_r", vmin=0, vmax=2, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                                fontsize=9,
                                fontweight="bold" if P[i, j] < .05 else "normal",
                                color="white" if abs(M[i, j] - 1) > .55 else "#222222")
            ax.set_xticks(range(len(ARCHS)))
            ax.set_xticklabels([a for _, a in ARCHS], fontsize=8)
            ax.set_yticks(range(len(METRICS)))
            ax.set_yticklabels([m for _, m in METRICS] if c_ == 0 else [], fontsize=8)
            ax.set_title(f"{tail} {int(FRAC*100)}% vs {rlab}", fontsize=10)
            ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=.02, pad=.02)
    cb.set_label("observed / expected overlap  (1.0 = chance)", fontsize=8)
    fig.suptitle("Do the extreme reaches coincide?  overlap of the top (and bottom) "
                 "quartile of reaches, ranked within mouse\n"
                 "1.00 = exactly what independence predicts · bold = Fisher p < 0.05",
                 fontsize=12, y=1.04)
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"topk_overlap.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved topk_overlap.png/.svg")

    json.dump({"frac": FRAC, "min_k": MIN_K, "cells": res}, OUT.open("w"), indent=1)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
