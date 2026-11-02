"""
tangling_principle.py
=====================
Two population-level comparisons of M1 and networks that do not rely on
reach-to-reach correspondence.

1. Russo-style time-point comparison. Per mouse, reach-averaged trajectories;
   Q(t) per time point (Russo tangling, top 6 PCs, eps = 0.1 x total variance)
   for M1, each network's hidden state, kinematics, and the muscles. Each system
   is compared with the SAME muscle data: fraction of time points with
   Q_sys(t) < Q_muscles(t), and median log2(Q_sys / Q_muscles).
   M1 control: spike-time-shuffled M1 (tangling_robust_cache m1_shuf).

2. Time course of tangling. Correlation (Spearman, over 50 time points) of the
   log Q(t) profile of each system with M1's profile in the same mouse.
   M1 ceiling: each mouse's M1 profile vs the mean profile of the other mice
   (leave-one-mouse-out); networks scored the same way are also reported.

Networks: original 20 seeds, all conditions/architectures, trained and
untrained (tangling_seed_cache.pkl). Stats: Wilcoxon paired by seed
(trained vs untrained), Holm over networks.

Output: tangling_principle.json, figures_mouse_ephys/tangling_principle.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_principle.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from metrics_vs_untrained import holm                                   # noqa: E402

FIG = HERE / "figures_mouse_ephys"
OUT = HERE / "tangling_principle.json"
CLAB = {"kin": "kin-driven", "fb25only": "delay 25", "fb50only": "delay 50", "cue": "cue only"}
ALAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "mlp": "MLP"}
UNTR = {"gru_linear": "rnn"}


def Qt(A, k=6, alpha=0.1):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    X = X @ Vt[:k].T
    dX = np.gradient(X, axis=0)
    eps = alpha * float(np.sum(X.var(0)))
    q = (np.sum((dX[:, None] - dX[None]) ** 2, -1) /
         (np.sum((X[:, None] - X[None]) ** 2, -1) + eps))
    np.fill_diagonal(q, 0.0)
    return q.max(1)


def vs_muscles(q, qm):
    return dict(below=float(np.mean(q < qm)), log2ratio=float(np.median(np.log2(q / qm))))


def prof_r(a, b):
    return float(spearmanr(np.log(a), np.log(b)).correlation)


def main():
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    nets = pickle.load(open(HERE / "tangling_seed_cache.pkl", "rb"))
    mice = c["mice"]
    Q = {s: {m: Qt(c["sys"][s][m]) for m in mice} for s in ("M1", "muscles", "kinematics")}
    Qsh = {m: [Qt(a) for a in c["m1_shuf"][m]] for m in mice}
    qm = Q["muscles"]

    # M1 leave-one-mouse-out profile and ceiling
    lM1 = {m: np.log(Q["M1"][m]) for m in mice}
    loo = {m: np.exp(np.mean([lM1[o] for o in mice if o != m], 0)) for m in mice}
    ceil = float(np.mean([prof_r(Q["M1"][m], loo[m]) for m in mice]))

    res = {"mice": mice, "ceiling_loo": ceil, "refs": {}, "nets": {}, "Qt": {}}
    for s in ("M1", "kinematics"):
        res["refs"][s] = {"vs_muscles": [vs_muscles(Q[s][m], qm[m]) for m in mice],
                          "profile_r": [prof_r(Q[s][m], Q["M1"][m]) for m in mice]}
    res["refs"]["muscles"] = {"profile_r": [prof_r(qm[m], Q["M1"][m]) for m in mice]}
    res["refs"]["M1_shuffle"] = {"vs_muscles": [dict(below=float(np.mean([np.mean(q < qm[m]) for q in Qsh[m]])),
                                                     log2ratio=float(np.mean([np.median(np.log2(q / qm[m])) for q in Qsh[m]])))
                                                for m in mice],
                                 "profile_r": [float(np.mean([prof_r(q, Q["M1"][m]) for q in Qsh[m]])) for m in mice]}
    res["Qt"] = {s: {m: Q[s][m].tolist() for m in mice} for s in Q}

    for (cond, tr, tag, s), d in nets.items():
        q = {m: Qt(d[m]) for m in mice}
        row = {"seed": s,
               "below": float(np.mean([np.mean(q[m] < qm[m]) for m in mice])),
               "log2ratio": float(np.mean([np.median(np.log2(q[m] / qm[m])) for m in mice])),
               "profile_r": float(np.mean([prof_r(q[m], Q["M1"][m]) for m in mice])),
               "profile_r_loo": float(np.mean([prof_r(q[m], loo[m]) for m in mice])),
               "Qt": {m: q[m].tolist() for m in mice}}
        res["nets"].setdefault(f"{cond}|{tr}|{tag}", []).append(row)

    # tests: trained vs untrained per network
    keys = [k for k in res["nets"] if "|trained|" in k]
    for stat in ("log2ratio", "profile_r"):
        ps = []
        for k in keys:
            cond, _, tag = k.split("|")
            u = res["nets"][f"{cond}|untrained|{UNTR.get(tag, tag)}"]
            a = np.array([r[stat] for r in sorted(res["nets"][k], key=lambda r: r["seed"])])
            b = np.array([r[stat] for r in sorted(u, key=lambda r: r["seed"])])
            ps.append(wilcoxon(a - b).pvalue)
        for k, p in zip(keys, holm(ps)):
            res.setdefault("tests", {}).setdefault(k, {})[stat] = float(p)
    store = {k: v for k, v in res.items()}
    store["nets"] = {k: [{kk: vv for kk, vv in r.items() if kk != "Qt"} for r in v] for k, v in res["nets"].items()}
    json.dump(store, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def report(res):
    mice = res["mice"]
    g = lambda d, k: np.mean([x[k] for x in d])                          # noqa: E731
    print("1) Q(t) vs muscles, per time point (reach-averaged, per mouse; mean over mice)")
    print(f"   {'system':30s}{'frac t below muscles':>22s}{'median log2(Q/Qmus)':>22s}")
    for s in ("M1", "M1_shuffle", "kinematics"):
        v = res["refs"][s]["vs_muscles"]
        print(f"   {s:30s}{g(v, 'below'):22.2f}{g(v, 'log2ratio'):+22.2f}"
              + ("   per mouse below: " + " ".join(f"{x['below']:.2f}" for x in v) if s == "M1" else ""))
    print(f"\n   {'network':30s}{'trained below':>15s}{'untr':>7s}{'trained log2':>14s}{'untr':>7s}{'p_holm':>9s}")
    for k, rows in res["nets"].items():
        cond, tr, tag = k.split("|")
        if tr != "trained":
            continue
        u = res["nets"][f"{cond}|untrained|{UNTR.get(tag, tag)}"]
        print(f"   {CLAB[cond] + ' ' + ALAB[tag]:30s}{g(rows, 'below'):15.2f}{g(u, 'below'):7.2f}"
              f"{g(rows, 'log2ratio'):+14.2f}{g(u, 'log2ratio'):+7.2f}{res['tests'][k]['log2ratio']:9.1e}")

    print(f"\n2) Q(t) time-course correlation with M1 (Spearman over 50 time points, same mouse; mean over mice)")
    print(f"   M1 leave-one-mouse-out ceiling: {res['ceiling_loo']:+.2f}")
    for s in ("kinematics", "muscles", "M1_shuffle"):
        print(f"   {s:30s}{np.mean(res['refs'][s]['profile_r']):+.2f}")
    print(f"\n   {'network':30s}{'trained':>9s}{'untr':>7s}{'p_holm':>9s}{'vs LOO-M1':>11s}")
    for k, rows in res["nets"].items():
        cond, tr, tag = k.split("|")
        if tr != "trained":
            continue
        u = res["nets"][f"{cond}|untrained|{UNTR.get(tag, tag)}"]
        print(f"   {CLAB[cond] + ' ' + ALAB[tag]:30s}{g(rows, 'profile_r'):+9.2f}{g(u, 'profile_r'):+7.2f}"
              f"{res['tests'][k]['profile_r']:9.1e}{g(rows, 'profile_r_loo'):+11.2f}")


def figure(res):
    mice = res["mice"]
    cols = plt.cm.tab10(np.arange(len(mice)))
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 4)
    qm = res["Qt"]["muscles"]

    def scatter(ax, getq, title):
        allv = []
        for j, m in enumerate(mice):
            x, y = np.array(qm[m]), np.array(getq(m))
            ax.scatter(x, y, s=7, color=cols[j], alpha=.6, label=f"M{m}")
            allv += [x, y]
        allv = np.concatenate(allv)
        lo, hi = allv.min() * .8, allv.max() * 1.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("muscle tangling Q(t)", fontsize=9); ax.set_title(title, fontsize=9.5)

    def first(k):
        return sorted(res["nets"][k], key=lambda r: r["seed"])[0]

    scatter(fig.add_subplot(gs[0, 0]), lambda m: res["Qt"]["M1"][m], "M1 vs muscles")
    fig.axes[-1].set_ylabel("system tangling Q(t)", fontsize=9)
    fig.axes[-1].legend(fontsize=6.5, loc="upper left")
    scatter(fig.add_subplot(gs[0, 1]), lambda m: first("cue|trained|rnn")["Qt"][m],
            f"cue-only GRU+MLP (trained, seed {first('cue|trained|rnn')['seed']})")
    scatter(fig.add_subplot(gs[0, 2]), lambda m: first("kin|trained|rnn")["Qt"][m],
            f"kin-driven GRU+MLP (trained, seed {first('kin|trained|rnn')['seed']})")

    # summary: median log2 ratio, trained vs untrained, per condition (GRU+MLP + others)
    ax = fig.add_subplot(gs[0, 3])
    order = [(c, t) for c in CLAB for t in ALAB if f"{c}|trained|{t}" in res["nets"]]
    for i, (c, t) in enumerate(order):
        tr = [r["log2ratio"] for r in res["nets"][f"{c}|trained|{t}"]]
        un = [r["log2ratio"] for r in res["nets"][f"{c}|untrained|{UNTR.get(t, t)}"]]
        ax.scatter([i - .15] * len(un), un, s=6, color="0.6")
        ax.scatter([i + .15] * len(tr), tr, s=6, color="C0")
    m1v = np.mean([x["log2ratio"] for x in res["refs"]["M1"]["vs_muscles"]])
    shv = np.mean([x["log2ratio"] for x in res["refs"]["M1_shuffle"]["vs_muscles"]])
    kv = np.mean([x["log2ratio"] for x in res["refs"]["kinematics"]["vs_muscles"]])
    ax.axhline(m1v, color="green", lw=2, label="M1")
    ax.axhline(shv, color="green", ls=":", label="M1 spike-shuffled")
    ax.axhline(kv, color="red", ls="--", label="kinematics")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{CLAB[c]}\n{ALAB[t]}" for c, t in order], rotation=90, fontsize=6.5)
    ax.set_ylabel("median log2(Q_sys / Q_muscles)", fontsize=8.5)
    ax.set_title("below 0 = less tangled than muscles\ngrey untrained, blue trained", fontsize=9)
    ax.legend(fontsize=6.5)

    # time courses (normalised log Q, mean over mice)
    ax = fig.add_subplot(gs[1, :2])
    t = np.linspace(0, 1, 50)

    def prof(qd):
        return np.mean([np.log(np.array(qd[m])) - np.mean(np.log(qd[m])) for m in mice], 0)
    ax.plot(t, prof(res["Qt"]["M1"]), color="green", lw=3, label="M1")
    ax.plot(t, prof(res["Qt"]["kinematics"]), "--", color="red", label="kinematics")
    ax.plot(t, prof(res["Qt"]["muscles"]), ":", color="goldenrod", label="muscles")
    for k, col, lab in (("cue|trained|rnn", "C0", "cue GRU+MLP"), ("fb50only|trained|rnn", "C1", "delay 50 GRU+MLP"),
                        ("kin|trained|rnn", "C3", "kin-driven GRU+MLP"), ("cue|untrained|rnn", "0.5", "cue untrained")):
        P = np.mean([prof(r["Qt"]) for r in res["nets"][k]], 0)
        ax.plot(t, P, color=col, label=lab, ls="-" if "untrained" not in k else "-.")
    ax.set_xlabel("normalised reach time"); ax.set_ylabel("log Q(t), mean-centred")
    ax.set_title("Time course of tangling (mean over mice; networks mean over 20 seeds)", fontsize=9.5)
    ax.legend(fontsize=7.5, ncol=2)

    ax = fig.add_subplot(gs[1, 2:])
    for i, (c, tg) in enumerate(order):
        tr = [r["profile_r"] for r in res["nets"][f"{c}|trained|{tg}"]]
        un = [r["profile_r"] for r in res["nets"][f"{c}|untrained|{UNTR.get(tg, tg)}"]]
        ax.scatter([i - .15] * len(un), un, s=6, color="0.6")
        ax.scatter([i + .15] * len(tr), tr, s=6, color="C0")
        p = res["tests"][f"{c}|trained|{tg}"]["profile_r"]
        if p < .05:
            ax.text(i, max(tr + un) + .05, "***" if p < .001 else "**" if p < .01 else "*", ha="center")
    ax.axhline(res["ceiling_loo"], color="green", lw=2, label="M1 across-mouse ceiling")
    ax.axhline(np.mean(res["refs"]["kinematics"]["profile_r"]), color="red", ls="--", label="kinematics")
    ax.axhline(np.mean(res["refs"]["muscles"]["profile_r"]), color="goldenrod", ls=":", label="muscles")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{CLAB[c]}\n{ALAB[t]}" for c, t in order], rotation=90, fontsize=6.5)
    ax.set_ylabel("Spearman r, Q(t) profile vs M1", fontsize=8.5)
    ax.set_title("Does tangling rise and fall at the same reach phases as in M1?", fontsize=9.5)
    ax.legend(fontsize=7)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"tangling_principle.{ext}", dpi=140, bbox_inches="tight")
    print("\nsaved figures_mouse_ephys/tangling_principle.png/.svg")


if __name__ == "__main__":
    main()
