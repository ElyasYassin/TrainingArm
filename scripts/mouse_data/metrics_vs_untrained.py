"""
metrics_vs_untrained.py
=======================
Every rotation metric, trained vs untrained networks, for each input condition
(kin-driven, delay 25 ms, delay 50 ms, cue-only), with M1 and its spike shuffle
as reference.

Trajectories: the reach-averaged trajectories of tangling_seed_report.py
(tangling_seed_cache.pkl: 20 seeds x every condition x architecture, trained
and untrained; 6 mice, 203 v2 reaches, onset + 1/3 s, 50 points) and M1 raw
smoothed averages + 100 spike shuffles (tangling_robust_cache.pkl).

Metrics on each averaged trajectory:
    turns, R2_skew, Complex-eig, Antisymmetry, Circulation
        fixed_m1_compare.all_metrics (z-score per unit, reach_metrics on 6 PCs)
    Tangling
        Russo Q(t), median over t, top 6 PCs, eps = 0.1 x variance
        (tangling_robust.tangling) -- the validated version. reach_metrics' own
        tangling is not shown.

Significance (one test per condition x architecture x metric):
    unit        one network; its value = median over the 6 mice.
    pairing     untrained network s = the exact initial weights trained network
                s started from (torch.manual_seed(s) then cls(...), as in
                arch_seeds.py / arch_cue_train.py), so trained and untrained
                are paired by seed. Untrained GRU+linear is the same GRU as
                untrained GRU+MLP, so GRU+linear is paired with untrained GRU.
    test        two-sided Wilcoxon signed-rank on the 20 paired differences.
    correction  Holm over every test in the figure.
    effect      median of the paired log-ratio trained / untrained, and how
                many of the 20 seeds moved in that direction.

Output: metrics_vs_untrained.json,
        figures_mouse_ephys/metrics_vs_untrained.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python metrics_vs_untrained.py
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

from fixed_m1_compare import all_metrics                               # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import CONDS, CLAB                               # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
METRICS = [("tangling", "Tangling (Russo)", True), ("turns", "Net turns", False),
           ("r2_skew", "R²_skew", False), ("eigscore", "Complex-eig", False),
           ("antisym", "Antisymmetry", False), ("circ", "Circulation", False)]
ALAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "mlp": "MLP",
        "lstm": "LSTM"}
ACOL = {"rnn": "#2b8cbe", "gru_linear": "#4fa3d1", "pure_rnn": "#8c6bb1", "mlp": "#d1660d",
        "lstm": "#1b9e77"}
UNTR = {"gru_linear": "rnn"}
OUT = HERE / "metrics_vs_untrained.json"
STATE = HERE / "metrics_vs_untrained_vals.pkl"


def metrics_of(A):
    d = all_metrics(A)
    d["tangling"] = tangling(A, 6, 0.1, "median")
    return {mk: float(d[mk]) for mk, _, _ in METRICS}


def compute():
    if STATE.exists():
        return pickle.load(open(STATE, "rb"))
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    nets = pickle.load(open(HERE / "tangling_seed_cache.pkl", "rb"))
    mice = c["mice"]
    V = {"mice": mice, "M1": {m: metrics_of(c["sys"]["M1"][m]) for m in mice},
         "M1_shuf": {m: [metrics_of(S) for S in c["m1_shuf"][m]] for m in mice},
         "net": {}}
    print("   M1 done", flush=True)
    for i, (key, per) in enumerate(nets.items()):
        V["net"][key] = {m: metrics_of(per[m]) for m in mice}
        if i % 50 == 0:
            print(f"   {i}/{len(nets)} networks", flush=True)
    pickle.dump(V, open(STATE, "wb"))
    return V


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - r)))
        adj[i] = run
    return adj


def main():
    V = compute()
    mice = V["mice"]
    net_val = lambda key, mk: np.array([np.median([V["net"][key + (s,)][m][mk]  # noqa: E731
                                                    for m in mice]) for s in SEEDS])
    res = {"mice": mice, "M1": {}, "tests": []}
    for mk, _, _ in METRICS:
        real = np.median([V["M1"][m][mk] for m in mice])
        sh = np.median([[S[mk] for S in V["M1_shuf"][m]] for m in mice], 0)   # per draw
        res["M1"][mk] = dict(real=float(real), shuffle_lo=float(np.percentile(sh, 2.5)),
                             shuffle_hi=float(np.percentile(sh, 97.5)),
                             shuffle_median=float(np.median(sh)))
    # input (kinematics) and training target (muscles) references, same pipeline
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    for ref in ("kinematics", "muscles"):
        vals = {m: metrics_of(c["sys"][ref][m]) for m in mice}
        res[ref] = {mk: float(np.median([vals[m][mk] for m in mice])) for mk, _, _ in METRICS}
    for cond, _, archs in CONDS:
        for tag in archs:
            for mk, _, _ in METRICS:
                tr = net_val((cond, "trained", tag), mk)
                un = net_val((cond, "untrained", UNTR.get(tag, tag)), mk)
                d = tr - un
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                lr = np.log(np.abs(tr) + 1e-12) - np.log(np.abs(un) + 1e-12)
                res["tests"].append(dict(
                    cond=cond, arch=tag, metric=mk, trained=tr.tolist(), untrained=un.tolist(),
                    median_trained=float(np.median(tr)), median_untrained=float(np.median(un)),
                    ratio=float(np.exp(np.median(lr))),
                    n_up=int(np.sum(d > 0)), n_down=int(np.sum(d < 0)), p=p))
    for t, pa in zip(res["tests"], holm(np.array([t["p"] for t in res["tests"]]))):
        t["p_holm"] = float(pa)
        t.update(classify(t, res["kinematics"][t["metric"]], res["muscles"][t["metric"]]))
    res["n_tests"] = len(res["tests"])
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


CLOSE = 1.25          # within 1.25x counts as "at the same level"
VERDICT = {"beyond": ("beyond input", "#2f7d5c"), "muscle": ("toward muscles", "#b8860b"),
           "toward": ("toward input", "#b03030"), "none": ("no change", "#999999")}


def fold(a, b):
    return float(np.exp(abs(np.log(abs(a) + 1e-12) - np.log(abs(b) + 1e-12))))


def classify(t, kin, mus):
    """Is the trained-vs-untrained change something the input already has?
    untrained_copies_input  untrained within CLOSE of kinematics
    beyond   significant, and training moves the network AWAY from the kinematics
             level (and not onto the muscle level) -> generated by the network
    muscle   significant, away from kinematics, but lands within CLOSE of the
             muscle target while untrained was not -> could be the output target
    toward   significant, but training moves the network TOWARD the kinematics level
    none     not significant"""
    tr, un = t["median_trained"], t["median_untrained"]
    out = dict(untrained_copies_input=fold(un, kin) <= CLOSE,
               fold_untrained_kin=fold(un, kin), fold_trained_kin=fold(tr, kin),
               fold_trained_muscles=fold(tr, mus))
    if t["p_holm"] >= .05:
        out["verdict"] = "none"
    elif fold(tr, kin) <= fold(un, kin):
        out["verdict"] = "toward"
    elif fold(tr, mus) <= CLOSE < fold(un, mus):
        out["verdict"] = "muscle"
    else:
        out["verdict"] = "beyond"
    return out


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def report(res):
    print(f"\n{res['n_tests']} tests, Wilcoxon signed-rank paired by seed (n=20), Holm-corrected")
    for mk, lab, _ in METRICS:
        m1 = res["M1"][mk]
        print(f"\n{lab}   M1 {m1['real']:.3g}   kinematics {res['kinematics'][mk]:.3g}"
              f"   muscles {res['muscles'][mk]:.3g}")
        for t in [x for x in res["tests"] if x["metric"] == mk]:
            print(f"  {CLAB[t['cond']]:18s}{ALAB[t['arch']]:12s} untrained {t['median_untrained']:8.3g}"
                  f"{' (=kin)' if t['untrained_copies_input'] else '       '}"
                  f" -> trained {t['median_trained']:8.3g}  x{t['ratio']:5.2f}"
                  f"  p_holm {t['p_holm']:.1e} {stars(t['p_holm']):4s} {VERDICT[t['verdict']][0]}")
    print("\nVerdict counts (condition x metric):")
    for cond, _, _ in CONDS:
        print(f"  {CLAB[cond]:18s} " + "  ".join(
            f"{lab.split()[0]}: " + ",".join(
                f"{sum(t['verdict'] == v for t in res['tests'] if t['cond'] == cond and t['metric'] == mk)}{v[0]}"
                for v in ("beyond", "muscle", "toward", "none"))
            for mk, lab, _ in METRICS))


def figure(res):
    conds = [c for c, _, _ in CONDS]
    fig, axes = plt.subplots(len(METRICS), len(conds), figsize=(17, 3.0 * len(METRICS)),
                             sharey="row", squeeze=False)
    rng = np.random.default_rng(0)
    for i, (mk, lab, logy) in enumerate(METRICS):
        m1 = res["M1"][mk]
        for j, cond in enumerate(conds):
            ax = axes[i, j]
            T = [t for t in res["tests"] if t["cond"] == cond and t["metric"] == mk]
            ax.axhline(m1["real"], color="#111111", lw=1.4)
            ax.axhline(res["kinematics"][mk], color="#d62728", lw=1.3, ls="--")
            ax.axhline(res["muscles"][mk], color="#b8860b", lw=1.3, ls=":")
            for k, t in enumerate(T):
                col = ACOL[t["arch"]]
                for off, vals, filled in ((-.18, t["untrained"], False), (.18, t["trained"], True)):
                    x = k + off + rng.uniform(-.06, .06, len(vals))
                    ax.scatter(x, vals, s=11, color=col if filled else "white",
                               edgecolor=col, lw=.8, zorder=3)
                    ax.plot([k + off - .13, k + off + .13], [np.median(vals)] * 2,
                            color="#222222", lw=1.8, zorder=4)
                for a, b in zip(t["untrained"], t["trained"]):
                    ax.plot([k - .18, k + .18], [a, b], color=col, lw=.35, alpha=.35, zorder=2)
                vlab, vcol = VERDICT[t["verdict"]]
                ax.annotate(stars(t["p_holm"]) + ("" if t["verdict"] == "none" else "\n" + vlab),
                            (k, 1.0), xycoords=("data", "axes fraction"),
                            ha="center", va="top", fontsize=7.5, color=vcol,
                            fontweight="bold" if t["verdict"] != "none" else "normal")
            ax.set_xticks(range(len(T)))
            ax.set_xticklabels([ALAB[t["arch"]] for t in T], fontsize=8)
            ax.set_xlim(-.6, len(T) - .4)
            if logy:
                ax.set_yscale("log")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--", axis="y")
            if i == 0:
                ax.set_title(CLAB[cond], fontsize=12, pad=16)
            if j == 0:
                ax.set_ylabel(lab, fontsize=11)
    fig.suptitle("Trained (filled) vs untrained (open) networks, 20 seeds each; line = seed pair · "
                 "black = M1, red dashed = kinematics (input), gold dotted = muscles (target)\n"
                 "green 'beyond input' = training moves the network away from the kinematics level · "
                 "red 'toward input' = toward it · "
                 "stars: Wilcoxon signed-rank paired by seed, Holm-corrected over all "
                 f"{res['n_tests']} tests", fontsize=10.5, y=.995)
    plt.tight_layout(rect=(0, 0, 1, .985))
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"metrics_vs_untrained.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved metrics_vs_untrained.png/.svg")


if __name__ == "__main__":
    main()
