"""
similarity_to_m1.py
===================
Which input CONDITION, and which ARCHITECTURE, gives trained networks closest
to M1? Trained networks only, same values as metrics_vs_untrained.py
(metrics_vs_untrained_vals.pkl).

Distance to M1 for one network and metric:
    d = |log(net value) - log(M1 value)| per mouse, median over the 6 mice
    -> reported as fold-distance exp(d); 1.0 = identical to M1.
"Overall" = mean of d over the six metrics (geometric-mean fold-distance).

Comparisons (unit = one trained network; each architecture has 20 seeds):
  conditions     kin-driven / delay 25 / delay 50 / cue-only, pooled over the
                 three recurrent architectures (GRU+MLP, GRU+lin, vanilla RNN;
                 cue-only has no MLP, so MLP is left out to keep it fair)
                 -> 60 networks per condition.
  architectures  GRU+MLP / GRU+lin / vanilla RNN / MLP, pooled over kin-driven,
                 delay 25 and delay 50 (the conditions with all four)
                 -> 60 networks per architecture. Within-condition values,
                 including cue-only, are in the heatmap.
  test           Kruskal-Wallis across groups, then pairwise Mann-Whitney U
                 (two-sided), Holm-corrected within each family (conditions,
                 architectures) over all metrics. Mouse consistency: in how many
                 of the 6 mice the group-median network of A is closer than B's.

Output: similarity_to_m1.json,
        figures_mouse_ephys/similarity_to_m1_{heatmap,groups}.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python similarity_to_m1.py
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from metrics_vs_untrained import METRICS, ALAB, ACOL, SEEDS, holm, stars     # noqa: E402
from tangling_compare import CONDS, CLAB                                     # noqa: E402
from m1_link_common import OUT as FIGDIR                                     # noqa: E402

OUT = HERE / "similarity_to_m1.json"
MLIST = [(mk, lab) for mk, lab, _ in METRICS] + [("overall", "Overall (all 6)")]
COND_KEYS = [c for c, _, _ in CONDS]
REC = ["rnn", "gru_linear", "pure_rnn"]
ARCH_KEYS = ["rnn", "gru_linear", "pure_rnn", "mlp"]
ARCH_CONDS = ["kin", "fb25only", "fb50only"]
CCOL = {"kin": "#7f7f7f", "fb25only": "#e6a03c", "fb50only": "#c0661f", "cue": "#2f7d5c"}


def main():
    V = pickle.load(open(HERE / "metrics_vs_untrained_vals.pkl", "rb"))
    mice = V["mice"]

    # D[(cond, arch, seed)][metric] = per-mouse log distances (6,)
    D = {}
    for (cond, state, tag, s), per in V["net"].items():
        if state != "trained":
            continue
        d = {mk: np.array([abs(np.log(per[m][mk]) - np.log(V["M1"][m][mk])) for m in mice])
             for mk, _, _ in METRICS}
        d["overall"] = np.mean([d[mk] for mk, _, _ in METRICS], 0)
        D[(cond, tag, s)] = d

    def nets(conds, archs, mk):           # (n_networks, 6 mice)
        return np.array([D[(c, a, s)][mk] for c in conds for a in archs for s in SEEDS
                         if (c, a, s) in D])

    res = {"mice": mice, "heatmap": {}, "conditions": {}, "architectures": {}}
    for mk, _ in MLIST:
        res["heatmap"][mk] = {f"{c}|{a}": float(np.exp(np.median(np.median(nets([c], [a], mk), 1))))
                              for c, _, archs in CONDS for a in archs}

    def family(groups, sel, name):
        pairs_all = []
        for mk, _ in MLIST:
            X = {g: sel(g, mk) for g in groups}
            per_net = {g: np.median(X[g], 1) for g in groups}
            entry = dict(fold={g: float(np.exp(np.median(per_net[g]))) for g in groups},
                         per_net={g: per_net[g].tolist() for g in groups},
                         kruskal_p=float(kruskal(*per_net.values()).pvalue), pairs=[])
            for a, b in itertools.combinations(groups, 2):
                p = float(mannwhitneyu(per_net[a], per_net[b]).pvalue)
                ma, mb = np.median(X[a], 0), np.median(X[b], 0)
                pr = dict(a=a, b=b, p=p, closer=a if np.median(per_net[a]) < np.median(per_net[b]) else b,
                          mice_a_closer=int(np.sum(ma < mb)))
                entry["pairs"].append(pr)
                pairs_all.append(pr)
            res[name][mk] = entry
        for pr, pa in zip(pairs_all, holm(np.array([p["p"] for p in pairs_all]))):
            pr["p_holm"] = float(pa)

    family(COND_KEYS, lambda c, mk: nets([c], REC, mk), "conditions")
    family(ARCH_KEYS, lambda a, mk: nets(ARCH_CONDS, [a], mk), "architectures")
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    fig_heatmap(res)
    fig_groups(res)


def lab_of(g):
    return CLAB.get(g, ALAB.get(g, g))


def report(res):
    for name, groups, note in (("conditions", COND_KEYS, "recurrent archs pooled, 60 nets each"),
                               ("architectures", ARCH_KEYS, "kin + delay 25 + delay 50 pooled, 60 nets each")):
        print(f"\n{'=' * 100}\n{name.upper()} -- fold-distance from M1 ({note}); lower = closer\n{'=' * 100}")
        for mk, lab in MLIST:
            e = res[name][mk]
            order = sorted(groups, key=lambda g: e["fold"][g])
            print(f"\n{lab:18s} " + "  <  ".join(f"{lab_of(g)} x{e['fold'][g]:.2f}" for g in order)
                  + f"    (Kruskal p {e['kruskal_p']:.1e})")
            for pr in e["pairs"]:
                mc = pr["mice_a_closer"] if pr["closer"] == pr["a"] else 6 - pr["mice_a_closer"]
                other = pr["b"] if pr["closer"] == pr["a"] else pr["a"]
                print(f"    {lab_of(pr['closer']):18s} closer than {lab_of(other):18s}"
                      f" p_holm {pr['p_holm']:.1e} {stars(pr['p_holm']):4s}  mice {mc}/6")


def fig_heatmap(res):
    cols = [(c, a) for c, _, archs in CONDS for a in archs]
    M = np.array([[res["heatmap"][mk][f"{c}|{a}"] for c, a in cols] for mk, _ in MLIST])
    fig, ax = plt.subplots(figsize=(14, 5.2))
    im = ax.imshow(np.log2(M), cmap="viridis_r", aspect="auto", vmin=0, vmax=np.log2(8))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if np.log2(M[i, j]) < 1.2 else "black")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([ALAB[a] for _, a in cols], rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(MLIST)))
    ax.set_yticklabels([l for _, l in MLIST])
    x = 0
    for c, _, archs in CONDS:
        ax.text(x + (len(archs) - 1) / 2, -0.9, CLAB[c], ha="center", fontsize=10, fontweight="bold")
        if x:
            ax.axvline(x - .5, color="white", lw=3)
        x += len(archs)
    ax.axhline(len(MLIST) - 1.5, color="white", lw=3)
    cb = plt.colorbar(im, ax=ax, fraction=.025, pad=.01)
    cb.set_ticks(np.log2([1, 1.5, 2, 3, 4, 6, 8]))
    cb.set_ticklabels(["1", "1.5", "2", "3", "4", "6", "8"])
    cb.set_label("fold-distance from M1 (1 = same as M1)")
    ax.set_title("Trained networks: fold-distance from M1, median over 20 seeds (per-network value = "
                 "median over 6 mice) · darker = closer to M1", fontsize=10.5, pad=24)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"similarity_to_m1_heatmap.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_groups(res):
    fig, axes = plt.subplots(2, len(MLIST), figsize=(2.6 * len(MLIST), 8.2), squeeze=False)
    rng = np.random.default_rng(0)
    for row, (name, groups, cmap) in enumerate((("conditions", COND_KEYS, CCOL),
                                                ("architectures", ARCH_KEYS, ACOL))):
        for j, (mk, lab) in enumerate(MLIST):
            ax = axes[row, j]
            e = res[name][mk]
            for k, g in enumerate(groups):
                v = np.exp(e["per_net"][g])
                ax.scatter(k + rng.uniform(-.2, .2, len(v)), v, s=6, color=cmap[g], alpha=.6)
                ax.plot([k - .3, k + .3], [np.median(v)] * 2, color="#111111", lw=2)
            ax.axhline(1, color="#111111", lw=.8, ls=":")
            ax.set_yscale("log")
            fmt = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}")
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_minor_formatter(fmt)
            ax.tick_params(axis="y", which="both", labelsize=7)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([lab_of(g).replace(" (0 ms)", "").replace("only", "")
                                for g in groups], rotation=40, ha="right", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            # significant adjacent-in-rank pairs: draw bracket for best vs each other
            best = min(groups, key=lambda g: e["fold"][g])
            sig = [pr for pr in e["pairs"] if best in (pr["a"], pr["b"]) and pr["p_holm"] < .05
                   and pr["closer"] == best]
            ax.set_title(f"{lab}\nbest: {lab_of(best).replace(' (0 ms)', '')}"
                         f" (beats {len(sig)}/{len(groups) - 1})", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{'CONDITION' if row == 0 else 'ARCHITECTURE'}\n"
                              "fold-distance from M1", fontsize=10)
    fig.suptitle("Top: conditions (recurrent architectures pooled, 60 networks each) · Bottom: "
                 "architectures (kin + delay 25 + delay 50 pooled, 60 each) · 1 = same as M1 · "
                 "'beats' = Mann-Whitney vs best, Holm p<.05", fontsize=10, y=1.0)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"similarity_to_m1_groups.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved similarity_to_m1_heatmap / _groups (.png/.svg)")


if __name__ == "__main__":
    main()
