"""
training_toward_m1.py
=====================
Does training move networks CLOSER TO M1 than their own untrained
initialisation? Same networks, metrics and pairing as metrics_vs_untrained.py
(reads its cached values, metrics_vs_untrained_vals.pkl).

Distance to M1, per network, per mouse, per metric:
    d = |log(net value) - log(M1 value of that mouse)|
i.e. the fold-difference from the same mouse's M1, symmetric above/below.
Network distance = median over the 6 mice.

Test: trained vs untrained distance, Wilcoxon signed-rank paired by seed
(untrained s = trained s's initial weights), Holm over all tests.
Reported: median fold-distance untrained -> trained, seeds that moved closer,
and in how many mice the seed-median trained net is closer than the untrained.

Output: training_toward_m1.json, figures_mouse_ephys/training_toward_m1.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python training_toward_m1.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from metrics_vs_untrained import METRICS, ALAB, ACOL, UNTR, SEEDS, holm, stars  # noqa: E402
from tangling_compare import CONDS, CLAB                                       # noqa: E402
from m1_link_common import OUT as FIGDIR                                       # noqa: E402

OUT = HERE / "training_toward_m1.json"


def main():
    V = pickle.load(open(HERE / "metrics_vs_untrained_vals.pkl", "rb"))
    mice = V["mice"]

    def dist(key, mk):                       # seeds x mice
        return np.array([[abs(np.log(V["net"][key + (s,)][m][mk]) - np.log(V["M1"][m][mk]))
                          for m in mice] for s in SEEDS])

    tests = []
    for cond, _, archs in CONDS:
        for tag in archs:
            for mk, _, _ in METRICS:
                Dt = dist((cond, "trained", tag), mk)
                Du = dist((cond, "untrained", UNTR.get(tag, tag)), mk)
                dt, du = np.median(Dt, 1), np.median(Du, 1)
                diff = dt - du
                tests.append(dict(
                    cond=cond, arch=tag, metric=mk, trained=dt.tolist(), untrained=du.tolist(),
                    fold_trained=float(np.exp(np.median(dt))),
                    fold_untrained=float(np.exp(np.median(du))),
                    n_closer=int(np.sum(diff < 0)),
                    mice_closer=int(np.sum(np.median(Dt, 0) < np.median(Du, 0))),
                    p=float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0))
    for t, pa in zip(tests, holm(np.array([t["p"] for t in tests]))):
        t["p_holm"] = float(pa)
        t["verdict"] = ("closer" if np.median(t["trained"]) < np.median(t["untrained"])
                        else "further") if pa < .05 else "n.s."
    json.dump({"mice": mice, "tests": tests}, OUT.open("w"), indent=1)

    print(f"{len(tests)} tests; fold-distance from M1 (1.00 = equal to M1), untrained -> trained")
    for mk, lab, _ in METRICS:
        print(f"\n{lab}")
        for t in [x for x in tests if x["metric"] == mk]:
            print(f"  {CLAB[t['cond']]:18s}{ALAB[t['arch']]:12s} x{t['fold_untrained']:6.2f} -> "
                  f"x{t['fold_trained']:6.2f}   closer {t['n_closer']:2d}/20 seeds, "
                  f"{t['mice_closer']}/6 mice   p_holm {t['p_holm']:.1e}  {t['verdict']}")
    print("\nCount of significant 'closer' / 'further' per condition x metric:")
    for cond, _, _ in CONDS:
        row = []
        for mk, lab, _ in METRICS:
            T = [t for t in tests if t["cond"] == cond and t["metric"] == mk]
            row.append(f"{lab.split()[0]} {sum(t['verdict'] == 'closer' for t in T)}c/"
                       f"{sum(t['verdict'] == 'further' for t in T)}f/{len(T)}")
        print(f"  {CLAB[cond]:18s} " + "  ".join(row))
    figure(tests)


def figure(tests):
    conds = [c for c, _, _ in CONDS]
    fig, axes = plt.subplots(len(METRICS), len(conds), figsize=(17, 2.8 * len(METRICS)),
                             sharey="row", squeeze=False)
    rng = np.random.default_rng(0)
    for i, (mk, lab, _) in enumerate(METRICS):
        for j, cond in enumerate(conds):
            ax = axes[i, j]
            T = [t for t in tests if t["cond"] == cond and t["metric"] == mk]
            ax.axhline(1.0, color="#111111", lw=1.4)
            for k, t in enumerate(T):
                col = ACOL[t["arch"]]
                for off, vals, filled in ((-.18, t["untrained"], False), (.18, t["trained"], True)):
                    v = np.exp(vals)
                    ax.scatter(k + off + rng.uniform(-.06, .06, len(v)), v, s=11,
                               color=col if filled else "white", edgecolor=col, lw=.8, zorder=3)
                    ax.plot([k + off - .13, k + off + .13], [np.median(v)] * 2,
                            color="#222222", lw=1.8, zorder=4)
                for a, b in zip(t["untrained"], t["trained"]):
                    ax.plot([k - .18, k + .18], [np.exp(a), np.exp(b)], color=col,
                            lw=.35, alpha=.35, zorder=2)
                lab_s = {"closer": "closer", "further": "further", "n.s.": "n.s."}[t["verdict"]]
                ax.annotate(f"{stars(t['p_holm'])}\n{lab_s}" if t["verdict"] != "n.s." else "n.s.",
                            (k, 1.0), xycoords=("data", "axes fraction"), ha="center", va="top",
                            fontsize=7.5, color={"closer": "#2f7d5c", "further": "#b03030",
                                                 "n.s.": "#999999"}[t["verdict"]],
                            fontweight="bold" if t["verdict"] != "n.s." else "normal")
            ax.set_yscale("log")
            ax.set_xticks(range(len(T)))
            ax.set_xticklabels([ALAB[t["arch"]] for t in T], fontsize=8)
            ax.set_xlim(-.6, len(T) - .4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--", axis="y")
            if i == 0:
                ax.set_title(CLAB[cond], fontsize=12, pad=22)
            if j == 0:
                ax.set_ylabel(f"{lab}\nfold-distance from M1", fontsize=10)
    fig.suptitle("Distance from M1 (same mouse), untrained (open) vs trained (filled), 20 seeds; "
                 "1 = identical to M1 · green = training moves closer to M1, red = further · "
                 "Wilcoxon paired by seed, Holm-corrected", fontsize=10.5, y=.995)
    plt.tight_layout(rect=(0, 0, 1, .985))
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"training_toward_m1.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved training_toward_m1.png/.svg")


if __name__ == "__main__":
    main()
