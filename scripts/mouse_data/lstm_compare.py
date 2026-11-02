"""
lstm_compare.py
===============
Is the GRU's advantage over the vanilla RNN about gating? LSTM (MuscleLSTM:
2-layer LSTM, 128 units, linear readout -- GRU+lin with the cell swapped)
trained on every input condition, 20 seeds, same recipe as the GRUs
(arch_cue_train.py --archs lstm / arch_seeds.py --archs lstm).

Per network, the metrics_vs_untrained pipeline: reach-averaged hidden
trajectory per mouse (tangling_seed_report.build_nets: movement window,
resampled to 50 points, range-normalised), Russo tangling (6 PCs,
eps = 0.1 x variance, median over t), median over the 6 mice. Other
architectures are read from metrics_vs_untrained.json (same pipeline).
Shape similarity: 1 - Procrustes disparity vs M1 of the top-2 PC plane of the
per-reach z-scored average (trajectory_shape_match.py), mean over mice.

Stats: LSTM vs each architecture, Mann-Whitney over the 20 seeds (different
cells -> different initial weights, so not paired); LSTM trained vs untrained,
Wilcoxon paired by seed.

Output: lstm_compare.json, figures_mouse_ephys/lstm_compare.{png,svg},
        figures_mouse_ephys/lstm_trajectories.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python lstm_compare.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import procrustes
from scipy.stats import mannwhitneyu, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from shared_rotation_figure import zscored                             # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, CONDS, inputs_for, rangenorm         # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from trajectory_shape_match import plane                               # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
PREFIX = {c: p for c, p, _ in CONDS}
COND_ORDER = ["kin", "fb25only", "fb50only", "cue"]
CLAB = {"kin": "kin-driven", "fb25only": "delay 25", "fb50only": "delay 50", "cue": "cue only"}
ARCH_ORDER = ["rnn", "gru_linear", "lstm", "pure_rnn", "mlp"]
ALAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "lstm": "LSTM", "pure_rnn": "vanilla RNN", "mlp": "MLP"}
ACOL = {"rnn": "#2b8cbe", "gru_linear": "#4fa3d1", "lstm": "#2ca25f", "pure_rnn": "#8c6bb1", "mlp": "#d1660d"}
TRAIN_JSON = {"kin": "arch_seeds_lstm.json", "fb25only": "arch_fb25only_seeds.json",
              "fb50only": "arch_fb50only_seeds.json", "cue": "arch_cue_seeds.json"}
OUT = HERE / "lstm_compare.json"
FIG = HERE / "figures_mouse_ephys"


def sim(a, b):
    return 1.0 - procrustes(a, b)[2]


def load_data():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    mice = sorted(json.load(open(HERE / "reach_all_metrics.json"))["points"], key=int)
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
    M1 = {m: plane(np.stack([zscored(al[m][g]["m1_new"]) for g in gids[m]])) for m in mice}
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    return mice, M1, Xm, Mo


def run_net(cond, tag, s, trained, mice, Xm, Mo):
    torch.manual_seed(s)
    np.random.seed(s)
    U0, _ = inputs_for(cond, Xm[mice[0]][:1])
    n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
    if trained:
        n.load_state_dict(torch.load(HERE / f"{PREFIX[cond]}_{tag}_seed{s}.pt",
                                     map_location=DEVICE, weights_only=True))
    n.eval()
    avg, pl = {}, {}
    for m in mice:
        U, off = inputs_for(cond, Xm[m])
        with torch.no_grad():
            Ut = torch.from_numpy(U).to(DEVICE)
            H = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()[:, off:]
        R = [resample(h) for h in H]
        avg[m] = rangenorm(np.mean(R, 0))
        pl[m] = plane(np.stack([zscored(r) for r in R]))
    return avg, pl


def main():
    mice, M1, Xm, Mo = load_data()
    mvu = json.load(open(HERE / "metrics_vs_untrained.json"))
    m1_t = mvu["M1"]["tangling"]["real"]
    old = {(t["cond"], t["arch"]): t for t in mvu["tests"] if t["metric"] == "tangling"}
    res = {"mice": mice, "M1_tangling": m1_t, "conds": {}}
    keep_pl = {}
    for cond in COND_ORDER:
        rows = {"trained": [], "untrained": [], "shape": [], "shape_untrained": []}
        for s in SEEDS:
            for trained in (True, False):
                avg, pl = run_net(cond, "lstm", s, trained, mice, Xm, Mo)
                k = "trained" if trained else "untrained"
                rows[k].append(float(np.median([tangling(avg[m], 6, 0.1, "median") for m in mice])))
                rows["shape" if trained else "shape_untrained"].append(
                    float(np.mean([sim(M1[m], pl[m]) for m in mice])))
                if trained:
                    keep_pl[(cond, "lstm", s)] = pl
        tr = json.load(open(HERE / TRAIN_JSON[cond]))
        tr = tr["results"] if "results" in tr else tr
        rows["test_r2"] = {a: [v.get("test_r2", np.nan) for k, v in tr[a].items() if k.isdigit()]
                           for a in tr if a in ALAB}
        rows["others"] = {a: old[(cond, a)]["trained"] for a in ARCH_ORDER if (cond, a) in old}
        res["conds"][cond] = rows
        print(f"   {cond} done", flush=True)
    # representative (median-tangling) seed per architecture for the trajectory figure
    for cond in ("fb50only", "cue"):
        for a in ARCH_ORDER:
            vals = (res["conds"][cond]["trained"] if a == "lstm"
                    else res["conds"][cond]["others"].get(a))
            if vals is None:
                continue
            s = SEEDS[int(np.argsort(vals)[len(vals) // 2])]
            if (cond, a, s) not in keep_pl:
                keep_pl[(cond, a, s)] = run_net(cond, a, s, True, mice, Xm, Mo)[1]
            res["conds"][cond].setdefault("median_seed", {})[a] = s
    json.dump(res, OUT.open("w"), indent=1)
    pickle.dump({"M1": M1, "pl": keep_pl}, open(HERE / "lstm_compare_traj.pkl", "wb"))
    report(res)
    figure(res)
    traj_figure(res, M1, keep_pl)


def fold(v, m1):
    return float(np.exp(np.median(np.abs(np.log(np.asarray(v) / m1)))))


def report(res):
    m1 = res["M1_tangling"]
    print(f"\nTangling, median over 6 mice, 20 seeds; M1 = {m1:.3f}. x = median fold distance from M1")
    for cond in COND_ORDER:
        r = res["conds"][cond]
        L = np.array(r["trained"])
        print(f"\n {CLAB[cond]}")
        for a in ARCH_ORDER:
            v = L if a == "lstm" else r["others"].get(a)
            if v is None:
                continue
            v = np.asarray(v)
            r2 = r["test_r2"].get(a)
            r2s = f"  test R2 {np.nanmean(r2):.2f}" if r2 is not None and len(r2) and np.isfinite(np.nanmean(r2)) else ""
            cmp = "" if a == "lstm" else (f"   LSTM vs this: {'lower' if np.median(L) < np.median(v) else 'higher'}"
                                          f" tangling, MWU p {mannwhitneyu(L, v).pvalue:.1e}")
            print(f"   {ALAB[a]:12s} {np.median(v):.3f}  x{fold(v, m1):5.2f}{r2s}{cmp}")
        u = np.array(r["untrained"])
        print(f"   LSTM untrained {np.median(u):.3f}  trained<untrained in {np.sum(L < u)}/20, "
              f"Wilcoxon p {wilcoxon(L - u).pvalue:.1e}")
        print(f"   LSTM shape sim. vs M1 {np.mean(r['shape']):.2f} (untrained {np.mean(r['shape_untrained']):.2f})")


def figure(res):
    m1 = res["M1_tangling"]
    fig, axes = plt.subplots(1, len(COND_ORDER), figsize=(15, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, cond in zip(axes, COND_ORDER):
        r = res["conds"][cond]
        archs = [a for a in ARCH_ORDER if a == "lstm" or a in r["others"]]
        for k, a in enumerate(archs):
            v = np.asarray(r["trained"] if a == "lstm" else r["others"][a])
            ax.scatter(k + rng.uniform(-.12, .12, len(v)), v, s=14, color=ACOL[a], zorder=3)
            ax.plot([k - .25, k + .25], [np.median(v)] * 2, color="#222", lw=2, zorder=4)
        ax.axhline(m1, color="k", lw=1.4, label="M1")
        ax.set_yscale("log")
        ax.set_xticks(range(len(archs)))
        ax.set_xticklabels([ALAB[a] for a in archs], fontsize=8.5, rotation=30)
        ax.set_title(CLAB[cond], fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--", axis="y")
    axes[0].set_ylabel("tangling (median over mice)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Trained networks, 20 seeds each: LSTM (green) next to the GRUs, vanilla RNN and MLP · "
                 "black line = M1", fontsize=11)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"lstm_compare.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


def traj_figure(res, M1, pl):
    mice = res["mice"]
    for cond in ("fb50only", "cue"):
        ms = res["conds"][cond]["median_seed"]
        archs = [a for a in ARCH_ORDER if a in ms]
        fig, axes = plt.subplots(len(mice), len(archs), figsize=(3.1 * len(archs), 3.0 * len(mice)))
        for j, a in enumerate(archs):
            s = ms[a]
            for i, m in enumerate(mice):
                ax = axes[i, j]
                for P, c, lw in ((M1[m], "k", 2.4), (pl[(cond, a, s)][m], ACOL[a], 2.0)):
                    P = P / (np.linalg.norm(P, axis=1).max() + 1e-12)
                    ax.plot(P[:, 0], P[:, 1], "-", color=c, lw=lw)
                    ax.plot(P[0, 0], P[0, 1], "o", color=c, ms=4)
                ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#ccc")
                head = f"{ALAB[a]} (median seed {s})\n" if i == 0 else ""
                ax.set_title(f"{head}M{m} · shape sim. {sim(M1[m], pl[(cond, a, s)][m]):.2f}", fontsize=8.5)
        fig.suptitle(f"{CLAB[cond]}: a typical (median-tangling) seed of each architecture vs M1 (black)\n"
                     "reach-averaged trajectories, own top-2 PC plane; dot = reach start", fontsize=11, y=1.01)
        plt.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(FIG / f"lstm_trajectories_{cond}.{ext}", dpi=110, bbox_inches="tight")
        plt.close(fig)
    print("\nsaved lstm_compare.png, lstm_trajectories_fb50only.png, lstm_trajectories_cue.png")


if __name__ == "__main__":
    main()
