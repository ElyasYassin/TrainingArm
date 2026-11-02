"""
seed_distribution.py
====================
Do some seeds favour M1? Collects every per-seed M1 score already computed and
asks, per network (condition x architecture, 20 seeds):

  1 spread       mean, sd, min, max of each score across seeds; seeds that
                 are individually significant.
  2 best seed    is the best trained seed better than chance? Null = the best
                 of 20 untrained seeds (same architecture, same inputs).
  3 consistency  if some seeds really favour M1, their rank should agree across
                 independent measures: Spearman over seeds between every pair
                 of scores, and how often one seed is top-5 on most scores.
  4 training     is a seed's M1 score related to how well it fits the task
                 (test MSE)?

Scores (all: higher = more M1-like):
  mouse_r      across-mouse r of log tangling with M1 (tangling_seed_report)
  reach_Z      per-reach tangling Stouffer Z (reach_tangling_variants, base)
  reach_Zs2    same with 2x smoothing (the variant where M1 is reliable)
  rsa_partial  reach-RDM similarity beyond kinematics (m1_rsa_cca)
  cca_resid    held-out residual CCA minus reach-shuffled CCA (m1_rsa_cca)
  closeness    minus fold-distance of tangling level from M1 (metrics_vs_untrained)

Output: seed_distribution.json, figures_mouse_ephys/seed_distribution.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python seed_distribution.py
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from tangling_compare import CONDS, CLAB                               # noqa: E402
from metrics_vs_untrained import ALAB, ACOL, UNTR                      # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
SCORES = ["mouse_r", "reach_Z", "reach_Zs2", "rsa_partial", "cca_resid", "closeness"]
SLAB = {"mouse_r": "across-mouse r", "reach_Z": "per-reach Z", "reach_Zs2": "per-reach Z (2x smooth)",
        "rsa_partial": "RSA beyond kin", "cca_resid": "CCA resid - shuffle",
        "closeness": "tangling closeness"}
MSE = {"kin": "arch_seeds.json", "fb25only": "arch_fb25only_seeds.json",
       "fb50only": "arch_fb50only_seeds.json", "cue": "arch_cue_seeds.json"}
OUT = HERE / "seed_distribution.json"


def load_scores():
    ts = json.load(open(HERE / "tangling_seed_report.json"))["groups"]
    rv = json.load(open(HERE / "reach_tangling_variants.json"))["nets"]
    rc = json.load(open(HERE / "m1_rsa_cca.json"))["nets"]
    V = pickle.load(open(HERE / "metrics_vs_untrained_vals.pkl", "rb"))
    mice = V["mice"]
    S = {}
    for cond, _, archs in CONDS:
        for st in ("trained", "untrained"):
            for tag in archs:
                key = f"{cond}|{st}|{tag}"
                if key not in rc:
                    continue
                close = [-np.median([abs(np.log(V["net"][(cond, st, tag, s)][m]["tangling"])
                                         - np.log(V["M1"][m]["tangling"])) for m in mice]) for s in SEEDS]
                S[key] = dict(mouse_r=ts[key]["r"], reach_Z=rv[key]["base"], reach_Zs2=rv[key]["smooth2"],
                              rsa_partial=rc[key]["rsa_partial"],
                              cca_resid=list(np.array(rc[key]["cca_resid"]) - np.array(rc[key]["cca_resid_shuf"])),
                              closeness=close)
    return S


def main():
    S = load_scores()
    res = {"seeds": SEEDS, "nets": {}}
    for key, d in S.items():
        cond, st, tag = key.split("|")
        if st != "trained":
            continue
        U = S[f"{cond}|untrained|{UNTR.get(tag, tag)}"]
        A = np.array([d[s] for s in SCORES])                 # scores x seeds
        R = np.array([np.argsort(np.argsort(-a)) for a in A])  # rank 0 = best seed
        row = {"spread": {}, "best_vs_untrained": {}, "consistency": {}}
        for i, s in enumerate(SCORES):
            a, u = np.array(d[s]), np.array(U[s])
            row["spread"][s] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()),
                                    max=float(a.max()), best_seed=int(SEEDS[int(np.argmax(a))]),
                                    untr_mean=float(u.mean()), untr_sd=float(u.std(ddof=1)),
                                    n_sig=int(np.sum(a > 1.96)) if s.startswith("reach") else None)
            # null for the best trained seed: distribution of the max of 20 draws from the
            # untrained seeds (bootstrap), i.e. how good the best of 20 untrained nets gets
            boot = np.max(np.random.default_rng(i).choice(u, (5000, len(u))), 1)
            row["best_vs_untrained"][s] = float((1 + np.sum(boot >= a.max())) / (1 + len(boot)))
        rhos = [spearmanr(A[i], A[j]).correlation for i, j in itertools.combinations(range(len(SCORES)), 2)]
        row["consistency"] = dict(mean_pairwise_rho=float(np.nanmean(rhos)),
                                  pairwise={f"{SCORES[i]}~{SCORES[j]}": float(r) for (i, j), r in
                                            zip(itertools.combinations(range(len(SCORES)), 2), rhos)},
                                  top5_on_4plus=[int(SEEDS[k]) for k in range(len(SEEDS))
                                                 if np.sum(R[:, k] < 5) >= 4],
                                  mean_rank=[float(x) for x in R.mean(0)])
        mse_f = json.load(open(HERE / MSE[cond]))
        mse = np.array([mse_f.get("results", mse_f)[tag][str(s)]["test"] for s in SEEDS])
        row["training"] = {s: float(spearmanr(-mse, d[s]).correlation) for s in SCORES}
        res["nets"][key] = row
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(S)


def report(res):
    print("SPREAD ACROSS 20 SEEDS: trained mean ± sd [min, max]  (untrained mean ± sd)")
    for s in SCORES:
        print(f"\n  {SLAB[s]}")
        for key, r in res["nets"].items():
            x = r["spread"][s]
            sig = f"  indiv. sig {x['n_sig']}/20" if x["n_sig"] is not None else ""
            print(f"    {key:28s}{x['mean']:+7.3f} ± {x['sd']:.3f} [{x['min']:+.3f}, {x['max']:+.3f}]"
                  f"   ({x['untr_mean']:+.3f} ± {x['untr_sd']:.3f})   best seed {x['best_seed']:<4}"
                  f" vs best-of-20 untrained p {r['best_vs_untrained'][s]:.3f}{sig}")
    print("\nCONSISTENCY: do the same seeds score well on different measures?")
    print(f"  {'network':28s}{'mean pairwise rho':>18s}   seeds top-5 on >= 4 of {len(SCORES)} scores")
    for key, r in res["nets"].items():
        c = r["consistency"]
        print(f"  {key:28s}{c['mean_pairwise_rho']:+18.2f}   {c['top5_on_4plus'] or '-'}")
    print("\nTRAINING QUALITY: Spearman over seeds, task fit (-test MSE) vs M1 score")
    for key, r in res["nets"].items():
        print(f"  {key:28s}" + "  ".join(f"{s[:9]} {v:+.2f}" for s, v in r["training"].items()))


def figure(S):
    keys = [k for k in S if "|trained|" in k]
    fig, axes = plt.subplots(1, len(SCORES), figsize=(3.3 * len(SCORES), 6.5), sharey=True)
    rng = np.random.default_rng(0)
    for j, s in enumerate(SCORES):
        ax = axes[j]
        for i, k in enumerate(keys):
            cond, _, tag = k.split("|")
            u = S[f"{cond}|untrained|{UNTR.get(tag, tag)}"][s]
            ax.scatter(u, i + .18 + rng.uniform(-.06, .06, len(u)), s=8, facecolor="white",
                       edgecolor=ACOL[tag], lw=.6)
            ax.scatter(S[k][s], i - .18 + rng.uniform(-.06, .06, len(S[k][s])), s=10, color=ACOL[tag])
        ax.axvline(0 if s != "closeness" else np.nan, color="#111", lw=.8, ls=":")
        if s.startswith("reach"):
            ax.axvline(1.96, color="#b03030", lw=.8, ls="--")
        ax.set_title(SLAB[s], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--", axis="x")
    axes[0].set_yticks(range(len(keys)))
    axes[0].set_yticklabels([f"{CLAB[k.split('|')[0]]} · {ALAB[k.split('|')[2]]}" for k in keys], fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Every seed on every M1 score (filled = trained, open = untrained; right = more M1-like; "
                 "red dashed = individually significant Z)", fontsize=10.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"seed_distribution.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved seed_distribution.png/.svg")


if __name__ == "__main__":
    main()
