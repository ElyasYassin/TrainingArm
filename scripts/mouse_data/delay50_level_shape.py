"""
delay50_level_shape.py
======================
The two M1 <-> network similarities that are about resemblance rather than
co-variation, delay 50, 5 architectures x 20 seeds, trained and untrained.

LEVEL   tangling of the reach-averaged trajectory (Russo Q), median over the 6
        mice, as a fold distance from M1. Robustness: 6 M1 versions (edge
        cut/pad x sigma 20/30/40 ms, m1_rebuild_cache.pkl) x 18 tangling
        variants (K 3/6/10 x eps 0.05/0.1/0.2 x median/p90) = 108.
        Per variant: architecture order, gated < vanilla < MLP, trained <
        untrained (Wilcoxon by seed), GRU+MLP vs MLP (Mann-Whitney).

SHAPE   z-scored reach-averaged trajectory, top-k PCs (k = 2, 3), Procrustes
        similarity (1 - disparity; rotation, reflection, scaling allowed) with
        M1's, mean over mice. Is it more than generic?
          untrained   same seed, never trained
          shuffled M1 network vs M1 spike-time shuffle averages (structure in
                      M1 needed?)
          smooth null network vs random smooth trajectories (Gaussian-filtered
                      noise, 50 units, sigma matched to M1's lag-1 autocorr.)
          other mouse network of mouse A vs M1 of mouse B (mouse specific?)
          references  kinematics and muscles vs M1

Output: delay50_level_shape.json, figures_mouse_ephys/delay50_level_shape.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python delay50_level_shape.py
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import procrustes
from scipy.stats import mannwhitneyu, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from metrics_vs_untrained import SEEDS, UNTR                           # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import CLS, inputs_for, rangenorm                # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from arch_common import DEVICE                                         # noqa: E402
from delay50_corr_scatter import ARCH                                  # noqa: E402
from delay50_tangling_robust import lstm_avgs                          # noqa: E402
from lstm_compare import load_data, PREFIX                             # noqa: E402

COND = "fb50only"
M1_VERSIONS = [(e, s, "onset") for e in ("cut", "pad") for s in (20, 30, 40)]
TVARS = list(itertools.product((3, 6, 10), (0.05, 0.1, 0.2), ("median", "p90")))
N_SMOOTH = 200
OUT = HERE / "delay50_level_shape.json"
SHAPE_CACHE = HERE / "delay50_shape_avgs.pkl"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(3)


def zs(A):
    return (A - A.mean(0)) / (A.std(0) + 1e-10)


def proj(A, k):
    X = zs(A)
    X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T


def sim(a, b, k):
    return 1.0 - procrustes(proj(a, k), proj(b, k))[2]


# ------------------------------------------------------------------ data
def net_avgs(mice):
    """raw (not range-normalised) reach-averaged hidden trajectories, 20 seeds."""
    if SHAPE_CACHE.exists():
        return pickle.load(open(SHAPE_CACHE, "rb"))
    _, _, Xm, Mo = load_data()
    out = {}
    for tag, _, _ in ARCH:
        for trained in (True, False):
            t = tag if trained else UNTR.get(tag, tag)
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                U0, _ = inputs_for(COND, Xm[mice[0]][:1])
                n = CLS[t](U0.shape[-1], Mo).to(DEVICE)
                if trained:
                    n.load_state_dict(torch.load(HERE / f"{PREFIX[COND]}_{t}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                n.eval()
                for m in mice:
                    U, off = inputs_for(COND, Xm[m])
                    with torch.no_grad():
                        Ut = torch.from_numpy(U).to(DEVICE)
                        H = (n._hidden(Ut) if t == "mlp" else n.rnn(Ut)[0]).cpu().numpy()[:, off:]
                    out[(tag, "trained" if trained else "untrained", s, m)] = np.mean([resample(h) for h in H], 0)
        print(f"   {tag} averages done", flush=True)
    pickle.dump(out, open(SHAPE_CACHE, "wb"))
    return out


# ------------------------------------------------------------------ level
def level(mice, M1v, nets):
    res = []
    for (vkey, m1), (k, a, sm) in itertools.product(M1v.items(), TVARS):
        T = lambda A: tangling(A, k, a, sm)                             # noqa: E731
        m1lev = np.median([T(m1[m]) for m in mice])
        row = dict(m1=vkey, k=k, alpha=a, summ=sm, M1=float(m1lev), arch={})
        for tag, _, _ in ARCH:
            tr = np.array([np.median([T(nets[(COND, "trained", tag, s)][m]) for m in mice]) for s in SEEDS])
            un = np.array([np.median([T(nets[(COND, "untrained", UNTR.get(tag, tag), s)][m]) for m in mice])
                           for s in SEEDS])
            row["arch"][tag] = dict(fold=float(np.median(tr) / m1lev), fold_untr=float(np.median(un) / m1lev),
                                    n_tr_below_un=int(np.sum(tr < un)), p_tr_un=float(wilcoxon(tr - un).pvalue),
                                    vals=tr.tolist())
        g = {t: np.array(row["arch"][t]["vals"]) for t in row["arch"]}
        folds = {t: row["arch"][t]["fold"] for t in row["arch"]}
        row["order"] = sorted(folds, key=folds.get)
        row["gated_lt_vanilla_lt_mlp"] = bool(max(folds["rnn"], folds["gru_linear"], folds["lstm"])
                                              < folds["pure_rnn"] < folds["mlp"])
        row["p_gru_vs_mlp"] = float(mannwhitneyu(g["rnn"], g["mlp"]).pvalue)
        row["p_lstm_vs_vanilla"] = float(mannwhitneyu(g["lstm"], g["pure_rnn"]).pvalue)
        row["p_vanilla_vs_mlp"] = float(mannwhitneyu(g["pure_rnn"], g["mlp"]).pvalue)
        for t in row["arch"]:
            del row["arch"][t]["vals"]
        res.append(row)
    return res


# ------------------------------------------------------------------ shape
def smooth_sigma(m1, mice):
    """Gaussian sigma (samples) whose filtered white noise matches M1's lag-1 autocorrelation."""
    def ac1(A):
        X = zs(A)
        return float(np.mean(np.sum(X[1:] * X[:-1], 0) / np.sum(X * X, 0)))
    target = np.median([ac1(m1[m]) for m in mice])
    best, bs = 1e9, 1.0
    for s in np.arange(0.5, 15, 0.25):
        v = np.mean([ac1(gaussian_filter1d(rng.standard_normal((50, 50)), s, axis=0)) for _ in range(20)])
        if abs(v - target) < best:
            best, bs = abs(v - target), s
    return bs, target


def shape(mice, m1, m1_shuf, raw, refs, k):
    out = {"k": k}
    sig, ac = smooth_sigma(m1, mice)
    smooth = [gaussian_filter1d(rng.standard_normal((50, 50)), sig, axis=0) for _ in range(N_SMOOTH)]
    out["smooth_sigma_samples"], out["M1_lag1_ac"] = float(sig), float(ac)
    out["refs"] = {r: float(np.mean([sim(refs[r][m], m1[m], k) for m in mice])) for r in refs}
    out["M1_vs_smooth"] = float(np.mean([sim(S, m1[m], k) for m in mice for S in smooth[:50]]))
    out["arch"] = {}
    for tag, _, _ in ARCH:
        d = {}
        for tr in ("trained", "untrained"):
            t = tag if tr == "trained" else UNTR.get(tag, tag)
            A = lambda s, m: raw[(t, tr, s, m)]                         # noqa: E731
            d[tr] = [float(np.mean([sim(A(s, m), m1[m], k) for m in mice])) for s in SEEDS]
            if tr == "trained":
                d["shuffled_M1"] = [float(np.mean([np.mean([sim(A(s, m), S, k) for S in m1_shuf[m][:10]])
                                                   for m in mice])) for s in SEEDS]
                d["smooth"] = [float(np.mean([np.mean([sim(A(s, m), S, k) for S in smooth[:20]])
                                             for m in mice])) for s in SEEDS]
                d["other_mouse"] = [float(np.mean([sim(A(s, a), m1[b], k) for a in mice for b in mice if a != b]))
                                    for s in SEEDS]
        x = np.array(d["trained"])
        for key in ("untrained", "shuffled_M1", "smooth", "other_mouse"):
            d[f"p_vs_{key}"] = float(wilcoxon(x - np.array(d[key])).pvalue)
            d[f"n_above_{key}"] = int(np.sum(x > np.array(d[key])))
        out["arch"][tag] = d
    tr = {t: np.array(out["arch"][t]["trained"]) for t in out["arch"]}
    out["p_gru_vs_mlp"] = float(mannwhitneyu(tr["rnn"], tr["mlp"]).pvalue)
    out["p_lstm_vs_mlp"] = float(mannwhitneyu(tr["lstm"], tr["mlp"]).pvalue)
    out["p_gru_vs_vanilla"] = float(mannwhitneyu(tr["rnn"], tr["pure_rnn"]).pvalue)
    return out


# ------------------------------------------------------------------ main
def main():
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    mice = c["mice"]
    nets = pickle.load(open(HERE / "tangling_seed_cache.pkl", "rb"))
    nets.update(lstm_avgs(mice))
    M = pickle.load(open(HERE / "m1_rebuild_cache.pkl", "rb"))
    M1v = {f"{e}|{s}": {m: M["m1"][(e, s, a)][m].mean(0) for m in mice} for e, s, a in M1_VERSIONS}

    L = level(mice, M1v, nets)
    raw = net_avgs(mice)
    refs = {"kinematics": c["sys"]["kinematics"], "muscles": c["sys"]["muscles"]}
    S = {}
    for vkey in ("cut|20", "pad|30"):
        e, s = vkey.split("|")
        m1 = M1v[vkey]
        shuf = M["shuf"][(e, int(s), "onset")]
        for k in (2, 3):
            S[f"{vkey}|k{k}"] = shape(mice, m1, shuf, raw, refs, k)
            print(f"   shape {vkey} k{k} done", flush=True)
    json.dump({"mice": mice, "level": L, "shape": S}, OUT.open("w"), indent=1)
    report(L, S)
    figure(L, S)


def report(L, S):
    labs = {t: l for t, l, _ in ARCH}
    print(f"\nLEVEL over {len(L)} variants (6 M1 versions x 18 tangling variants)")
    for t, lab, _ in ARCH:
        f = np.array([r["arch"][t]["fold"] for r in L])
        fu = np.array([r["arch"][t]["fold_untr"] for r in L])
        nb = np.array([r["arch"][t]["n_tr_below_un"] for r in L])
        print(f"  {lab:12s} x{np.median(f):5.1f} from M1 [{f.min():.1f}-{f.max():.1f}]   untrained x{np.median(fu):5.1f}"
              f"   trained < untrained: median {int(np.median(nb))}/20 seeds (min {nb.min()})")
    print(f"  gated < vanilla < MLP in {sum(r['gated_lt_vanilla_lt_mlp'] for r in L)}/{len(L)} variants")
    for key in ("p_gru_vs_mlp", "p_lstm_vs_vanilla", "p_vanilla_vs_mlp"):
        p = np.array([r[key] for r in L])
        print(f"  {key:18s} p < .05 in {np.sum(p < .05)}/{len(L)} (max p {p.max():.3g})")
    from collections import Counter
    print("  most common orders:", Counter(" < ".join(labs[t] for t in r["order"]) for r in L).most_common(3))
    for key, s in S.items():
        print(f"\nSHAPE {key}  (Procrustes similarity, mean over mice; M1 lag-1 ac {s['M1_lag1_ac']:.3f} -> "
              f"smooth sigma {s['smooth_sigma_samples']} samples)")
        print("  refs: " + "  ".join(f"{r} {v:.2f}" for r, v in s["refs"].items()) +
              f"   M1 vs random smooth {s['M1_vs_smooth']:.2f}")
        print(f"  {'':12s}{'trained':>9}{'untrained':>11}{'shuf M1':>9}{'smooth':>8}{'oth mouse':>11}"
              f"   seeds above: untr / shufM1 / smooth / oth")
        for t, lab, _ in ARCH:
            d = s["arch"][t]
            print(f"  {lab:12s}{np.mean(d['trained']):9.2f}{np.mean(d['untrained']):11.2f}{np.mean(d['shuffled_M1']):9.2f}"
                  f"{np.mean(d['smooth']):8.2f}{np.mean(d['other_mouse']):11.2f}   "
                  f"{d['n_above_untrained']:2d} / {d['n_above_shuffled_M1']:2d} / {d['n_above_smooth']:2d} / {d['n_above_other_mouse']:2d}"
                  f"   (p {d['p_vs_untrained']:.3f} / {d['p_vs_shuffled_M1']:.3f} / {d['p_vs_smooth']:.3f} / {d['p_vs_other_mouse']:.3f})")
        print(f"  GRU+MLP vs MLP p {s['p_gru_vs_mlp']:.3g}; LSTM vs MLP p {s['p_lstm_vs_mlp']:.3g}; "
              f"GRU+MLP vs vanilla p {s['p_gru_vs_vanilla']:.3g}")


def figure(L, S):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    for i, (t, lab, col) in enumerate(ARCH):
        f = [r["arch"][t]["fold"] for r in L]
        fu = [r["arch"][t]["fold_untr"] for r in L]
        ax.scatter(i + .15 + rng.uniform(-.08, .08, len(f)), f, s=6, color=col, alpha=.5)
        ax.scatter(i - .15 + rng.uniform(-.08, .08, len(fu)), fu, s=6, facecolor="white", edgecolor=col, alpha=.5)
        ax.plot([i + .02, i + .28], [np.median(f)] * 2, color=col, lw=3)
        ax.plot([i - .28, i - .02], [np.median(fu)] * 2, color=col, lw=3, alpha=.5)
    ax.axhline(1, color="k", lw=1.2, ls="--")
    ax.text(4.45, 1.05, "M1", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH])
    ax.set_ylabel("tangling / M1 tangling (median over mice)")
    ax.set_title(f"LEVEL: {len(L)} variants (M1 smoothing/edges x K x eps x summary)\n"
                 "open = untrained, filled = trained", loc="left", fontsize=10)
    ax = axes[1]
    s = S["pad|30|k2"]
    keys = [("untrained", "untrained", "white"), ("shuffled_M1", "vs shuffled M1", "#bbb"),
            ("smooth", "vs random smooth", "#ddd"), ("other_mouse", "vs other mouse's M1", "#999")]
    w = .17
    for i, (t, lab, col) in enumerate(ARCH):
        d = s["arch"][t]
        ax.bar(i - 2 * w, np.mean(d["trained"]), w, color=col, label="trained vs M1" if i == 0 else None)
        for j, (key, kl, kc) in enumerate(keys, -1):
            ax.bar(i + j * w, np.mean(d[key]), w, color=kc, edgecolor=col, label=kl if i == 0 else None)
    for r, v in s["refs"].items():
        ax.axhline(v, ls=":", color="#555", lw=1)
        ax.text(4.5, v, r, fontsize=7, va="bottom")
    ax.set_ylim(0.3, 1)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH])
    ax.set_ylabel("Procrustes similarity (top-2 PCs, mean over mice)")
    ax.set_title("SHAPE (M1 pad, sigma 30 ms): trained vs nulls", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2, axis="y")
    fig.suptitle("Delay 50: does M1 resemble the networks? (20 seeds per architecture)", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"delay50_level_shape.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
