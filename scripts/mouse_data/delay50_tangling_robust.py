"""
delay50_tangling_robust.py
==========================
Delay-50 across-mouse tangling correlation with M1, and what training adds,
under every analysis choice:

  M1 normalisation   raw Hz | soft (rate / (range + 5 Hz), Russo) | range
                     (rate / range, as the networks)
  K (top PCs)        3, 6, 10
  ALPHA              eps = ALPHA x variance, 0.05, 0.1, 0.2
  summary of Q(t)    median, 90th percentile             -> 54 variants

Per variant and architecture, over 20 seeds (log tangling, 6 mice):
  r_tr      Pearson r, trained network vs M1
  r_un      Pearson r, its untrained twin (same initial weights) vs M1
  partial   r(trained, M1 | untrained twin) -- what training adds
  n_pos     seeds with partial > 0

Networks: reach-averaged, range-normalised hidden trajectories
(tangling_seed_cache.pkl; LSTM built here with lstm_compare.run_net).

Output: delay50_tangling_robust.json, figures_mouse_ephys/delay50_tangling_robust.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python delay50_tangling_robust.py
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from metrics_vs_untrained import SEEDS, UNTR                           # noqa: E402
from tangling_robust import tangling, KS, ALPHAS, SUMS                 # noqa: E402
from tangling_compare import rangenorm                                 # noqa: E402
from delay50_corr_scatter import ARCH                                  # noqa: E402

COND = "fb50only"
NORMS = {"raw": lambda A: A, "soft": lambda A: rangenorm(A, 5.0), "range": lambda A: rangenorm(A)}
LSTM_AVG = HERE / "delay50_lstm_avgs.pkl"
OUT = HERE / "delay50_tangling_robust.json"
FIG = HERE / "figures_mouse_ephys"


def lstm_avgs(mice):
    if LSTM_AVG.exists():
        return pickle.load(open(LSTM_AVG, "rb"))
    from lstm_compare import load_data, run_net
    _, _, Xm, Mo = load_data()
    out = {(COND, "trained" if tr else "untrained", "lstm", s): run_net(COND, "lstm", s, tr, mice, Xm, Mo)[0]
           for s in SEEDS for tr in (True, False)}
    pickle.dump(out, open(LSTM_AVG, "wb"))
    return out


def partial(a, b, z):
    rab, raz, rbz = pearsonr(a, b)[0], pearsonr(a, z)[0], pearsonr(b, z)[0]
    return (rab - raz * rbz) / np.sqrt((1 - raz ** 2) * (1 - rbz ** 2))


def main():
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    mice = c["mice"]
    nets = pickle.load(open(HERE / "tangling_seed_cache.pkl", "rb"))
    nets.update(lstm_avgs(mice))
    res = {"mice": mice, "variants": []}
    for norm, k, al, sm in itertools.product(NORMS, KS, ALPHAS, SUMS):
        T = lambda A: np.log(tangling(A, k, al, sm))                    # noqa: E731
        y = np.array([T(NORMS[norm](c["sys"]["M1"][m])) for m in mice])
        v = dict(norm=norm, k=k, alpha=al, summ=sm, arch={})
        for tag, _, _ in ARCH:
            rt, ru, pr = [], [], []
            for s in SEEDS:
                t = np.array([T(nets[(COND, "trained", tag, s)][m]) for m in mice])
                u = np.array([T(nets[(COND, "untrained", UNTR.get(tag, tag), s)][m]) for m in mice])
                rt.append(pearsonr(t, y)[0]), ru.append(pearsonr(u, y)[0]), pr.append(partial(t, y, u))
            v["arch"][tag] = dict(r_tr=float(np.mean(rt)), r_un=float(np.mean(ru)),
                                  partial=float(np.mean(pr)), n_pos=int(np.sum(np.array(pr) > 0)))
        res["variants"].append(v)
        print(f"  {norm:5s} K{k:<2d} a{al:<4} {sm:6s} " + "  ".join(
            f"{tag[:5]} {v['arch'][tag]['partial']:+.2f}({v['arch'][tag]['n_pos']:2d})" for tag, _, _ in ARCH),
            flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    summary(res)
    figure(res)


def summary(res):
    print("\nAcross variants (median [min, max]); n_pos = seeds out of 20 with partial > 0")
    for norm in [None, *NORMS]:
        vs = [v for v in res["variants"] if norm in (None, v["norm"])]
        print(f"\n M1 norm: {norm or 'ALL'} ({len(vs)} variants)")
        print(f"   {'':12s}{'r trained':>20}{'r untrained':>20}{'partial r':>20}{'n_pos':>16}")
        for tag, lab, _ in ARCH:
            f = lambda key: np.array([v["arch"][tag][key] for v in vs])  # noqa: E731
            cell = lambda a: f"{np.median(a):+.2f} [{a.min():+.2f},{a.max():+.2f}]"  # noqa: E731
            npos = f("n_pos")
            print(f"   {lab:12s}{cell(f('r_tr')):>20}{cell(f('r_un')):>20}{cell(f('partial')):>20}"
                  f"{int(np.median(npos)):>8d} [{npos.min()}-{npos.max()}]")


def figure(res):
    keys = [("r_tr", "r, trained vs M1"), ("r_un", "r, untrained vs M1"),
            ("partial", "partial r (what training adds)")]
    mk = {"raw": "o", "soft": "s", "range": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (key, title) in zip(axes, keys):
        for i, (tag, lab, col) in enumerate(ARCH):
            for j, norm in enumerate(NORMS):
                vals = [v["arch"][tag][key] for v in res["variants"] if v["norm"] == norm]
                x = i + (j - 1) * .22 + np.linspace(-.07, .07, len(vals))
                ax.scatter(x, vals, s=14, marker=mk[norm], color=col, alpha=.7, lw=0)
            allv = [v["arch"][tag][key] for v in res["variants"]]
            ax.plot([i - .33, i + .33], [np.median(allv)] * 2, color=col, lw=2.5)
        ax.axhline(0, color="#333", lw=1)
        ax.set_xticks(range(len(ARCH)))
        ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.2, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mean over 20 seeds, 6 mice")
    for norm in NORMS:
        axes[2].scatter([], [], marker=mk[norm], color="#666", label=f"M1 {norm}")
    axes[2].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Delay 50 tangling vs M1 across mice, 54 analysis variants "
                 "(3 M1 normalisations x K 3/6/10 x eps 0.05/0.1/0.2 x median/p90); bar = median",
                 fontsize=11.5)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"delay50_tangling_robust.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
