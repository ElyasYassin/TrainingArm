"""
m1_rebuild.py
=============
Rebuild reach-averaged M1 with the three preprocessing problems fixed, and
rerun the delay-50 tangling tests on every version.

Problems in the original M1 (fixed_m1_compare / tangling_robust):
  edge   spikes binned only inside [onset, onset + 1/3 s], then smoothed with
         'reflect' edges -> distorted first/last ~40 ms
  align  onset -> reachMax varies 27-320 ms inside the fixed window, no
         warping, so the peak lands at a different phase each reach (M97:
         median 40 ms vs 120-140 ms for the other mice)
  sigma  20 ms smoothing on 14-90 reaches

Versions (M1), 2 x 3 x 2 = 12:
  edge   cut (original) | pad (bin onset - 0.2 s .. onset + 0.533 s, smooth, cut)
  sigma  20 | 30 | 40 ms
  align  onset (original) | warp: piecewise-linear time warp per reach so that
         reachMax falls at the median peak fraction of all reaches. The SAME
         warp is applied to every network's and the kinematics' per-reach
         trajectories, so M1 and networks stay on one clock.

Tests per version (delay 50; networks 5 archs x 5 seeds, trained + untrained):
  shuffle   M1 averaged tangling vs spike-time shuffle (N_SHUF draws), mice
            below the shuffle at p < .05 (is the version still signal?)
  across    across-mouse r, trained / untrained / partial | untrained twin,
            log tangling, mean over seeds; also without M97; over K 3/6/10 x
            median/p90
  within    unit-split reliability of reach influence (the diagnostic that
            failed, r = +0.05); median splits by peak speed / amplitude /
            muscle drive vs random splits; reach-influence r with networks

Output: m1_rebuild.json, figures_mouse_ephys/m1_rebuild.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python m1_rebuild.py
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from m1_alignment_fix import ONSET, MODEL_WIN, REACHES_RAW, FPS        # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, BIN                   # noqa: E402
from fixed_m1_compare import fast_resample                             # noqa: E402
from tangling_compare import rangenorm                                 # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from within_mouse_split import build, SEEDS, ARCH, influence, zwithin, resid, corr  # noqa: E402

PAD = 0.2
EDGES, SIGMAS, ALIGNS = ("cut", "pad"), (20, 30, 40), ("onset", "warp")
N_SHUF, N_RAND, N_PERM, N_UNITSPLIT = 50, 300, 1000, 10
TVARS = [(k, s) for k in (3, 6, 10) for s in ("median", "p90")]
OUT = HERE / "m1_rebuild.json"
CACHE = HERE / "m1_rebuild_cache.pkl"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(11)


# ------------------------------------------------------------------ M1 versions
def peak_frac(g):
    k = [k for k in REACHES_RAW["index"] if int(REACHES_RAW["index"][k]) == g][0]
    d = (float(REACHES_RAW["reachMax"][k]) - float(REACHES_RAW["reachInit"][k])) / FPS
    return float(np.clip(d / MODEL_WIN, 0.02, 0.98))


def warp(A, f, F):
    """(T, D) on [0, 1] -> (T, D) with source time f mapped to target F."""
    u = np.linspace(0, 1, len(A))
    src = np.where(u < F, u / F * f, f + (u - F) / (1 - F) * (1 - f))
    return interp1d(u, A, axis=0)(src)


def counts(m, g, edge):
    t0 = ONSET[g]
    lo, hi = (t0, t0 + MODEL_WIN) if edge == "cut" else (t0 - PAD, t0 + MODEL_WIN + PAD)
    e = np.arange(lo, hi + BIN, BIN)
    return np.stack([np.histogram(sp, bins=e)[0] for sp in spikes_by_mouse[str(m)]], 1).astype(float)


def rates(C, edge, sigma_ms):
    R = gaussian_filter1d(C / BIN, sigma_ms / 1000 / BIN, axis=0)
    if edge == "pad":
        p = int(round(PAD / BIN))
        R = R[p:len(R) - p]
    return fast_resample(R)


def shuffle(C):
    out = np.zeros_like(C)
    for u in range(C.shape[1]):
        n = int(C[:, u].sum())
        np.add.at(out[:, u], rng.integers(0, len(C), n), 1)
    return out


def build_m1(D):
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    mice, gids = D["mice"], D["gids"]
    fr = {m: np.array([peak_frac(g) for g in gids[m]]) for m in mice}
    F = float(np.median(np.concatenate(list(fr.values()))))
    M = {"F": F, "frac": fr, "m1": {}, "shuf": {}}
    for edge in EDGES:
        Cs = {m: [counts(m, g, edge) for g in gids[m]] for m in mice}
        ku = {m: np.where(np.mean([C[int(round(PAD / BIN)):-int(round(PAD / BIN))].sum(0) if edge == "pad"
                                   else C.sum(0) for C in Cs[m]], 0) >= 1.0)[0] for m in mice}
        for sig, al in itertools.product(SIGMAS, ALIGNS):
            key = (edge, sig, al)
            M["m1"][key], M["shuf"][key] = {}, {}
            for m in mice:
                R = np.stack([rates(C, edge, sig)[:, ku[m]] for C in Cs[m]])
                if al == "warp":
                    R = np.stack([warp(r, f, F) for r, f in zip(R, fr[m])])
                M["m1"][key][m] = R.astype(np.float32)
                sh = []
                for _ in range(N_SHUF):
                    S = np.stack([rates(shuffle(C), edge, sig)[:, ku[m]] for C in Cs[m]])
                    if al == "warp":
                        S = np.stack([warp(r, f, F) for r, f in zip(S, fr[m])])
                    sh.append(S.mean(0))
                M["shuf"][key][m] = sh
            print(f"   M1 {key} built", flush=True)
    pickle.dump(M, open(CACHE, "wb"))
    return M


def warp_all(D, M):
    """networks / kinematics / muscles, same per-reach warp as M1."""
    W = {}
    for name, per in D["sys"].items():
        if name == "M1":
            continue
        W[name] = {m: np.stack([warp(r, f, M["F"]) for r, f in zip(per[m], M["frac"][m])]).astype(np.float32)
                   for m in D["mice"]}
    return W


# ------------------------------------------------------------------ tests
def T(A, k=6, s="median"):
    return np.log(tangling(A, k, 0.1, s))


def partial(a, b, z):
    rab, raz, rbz = pearsonr(a, b)[0], pearsonr(a, z)[0], pearsonr(b, z)[0]
    return (rab - raz * rbz) / np.sqrt((1 - raz ** 2) * (1 - rbz ** 2))


def test_version(mice, R1, shuf, nets):
    """R1: {m: (n, 50, U)} M1 per reach (raw Hz); nets: {name: {m: (n, 50, H)}}."""
    out = {}
    avg1 = {m: R1[m].mean(0) for m in mice}
    # shuffle
    real = {m: T(avg1[m]) for m in mice}
    p = {m: float((1 + sum(T(S) <= real[m] for S in shuf[m])) / (1 + len(shuf[m]))) for m in mice}
    out["tangling"] = {m: float(np.exp(real[m])) for m in mice}
    out["shuffle_p"] = p
    out["n_beat_shuffle"] = int(sum(v < .05 for v in p.values()))
    # across mice
    navg = {name: {m: rangenorm(nets[name][m].mean(0)) for m in mice} for name in nets}
    out["across"] = {}
    for k, s in TVARS:
        y = np.array([T(avg1[m], k, s) for m in mice])
        keep = [i for i, m in enumerate(mice) if m != "97"]
        row = {}
        for tag, _, _ in ARCH:
            rt, ru, pr, rt5 = [], [], [], []
            for sd in SEEDS:
                t = np.array([T(navg[f"{tag}|trained|{sd}"][m], k, s) for m in mice])
                u = np.array([T(navg[f"{tag}|untrained|{sd}"][m], k, s) for m in mice])
                rt.append(pearsonr(t, y)[0]), ru.append(pearsonr(u, y)[0]), pr.append(partial(t, y, u))
                rt5.append(pearsonr(t[keep], y[keep])[0])
            row[tag] = dict(r_tr=float(np.mean(rt)), r_un=float(np.mean(ru)), partial=float(np.mean(pr)),
                            r_tr_no97=float(np.mean(rt5)))
        out["across"][f"K{k}_{s}"] = row
    return out


def test_within(mice, R1, nets, props):
    V = (6, 0.1, "median", "raw")
    out = {}
    rel = []
    for _ in range(N_UNITSPLIT):
        La, Lb = {}, {}
        for m in mice:
            u = rng.permutation(R1[m].shape[-1])
            h = len(u) // 2
            La[m] = influence(R1[m][..., u[:h]], "M1", V)
            Lb[m] = influence(R1[m][..., u[h:]], "M1", V)
        rel.append(corr(zwithin(La, mice), zwithin(Lb, mice)))
    out["unit_split_reliability"] = float(np.mean(rel))
    # median splits vs random splits
    def lt(R, idx):
        return T(R[idx].mean(0))
    sp = {}
    for prop in ("peak speed", "amplitude", "muscle drive"):
        for m in mice:
            o = np.argsort(props[m][prop])
            h = len(o) // 2
            d = lt(R1[m], o[-h:]) - lt(R1[m], o[:h])
            null = [lt(R1[m], q[:h]) - lt(R1[m], q[h:2 * h]) for q in (rng.permutation(len(o)) for _ in range(N_RAND))]
            sp[f"{prop}|{m}"] = float((1 + np.sum(np.abs(null) >= abs(d))) / (1 + N_RAND))
    out["split_p"] = sp
    out["n_split_sig"] = int(sum(v < .05 for v in sp.values()))
    # reach influence vs networks
    y = zwithin({m: influence(R1[m], "M1", V) for m in mice}, mice)
    out["influence_r"] = {}
    for tag, _, _ in ARCH:
        tr = [zwithin({m: influence(nets[f"{tag}|trained|{s}"][m], "net", V) for m in mice}, mice) for s in SEEDS]
        un = [zwithin({m: influence(nets[f"{tag}|untrained|{s}"][m], "net", V) for m in mice}, mice) for s in SEEDS]
        out["influence_r"][tag] = dict(r_tr=float(np.mean([corr(x, y) for x in tr])),
                                       r_un=float(np.mean([corr(x, y) for x in un])),
                                       partial=float(np.mean([corr(resid(a, b), y) for a, b in zip(tr, un)])))
    return out


# ------------------------------------------------------------------ main
def main():
    D = build()
    mice = D["mice"]
    M = build_m1(D)
    print(f"median peak fraction F = {M['F']:.2f} ({M['F'] * MODEL_WIN * 1000:.0f} ms)")
    nets_on = {k: v for k, v in D["sys"].items() if k != "M1"}
    nets_w = warp_all(D, M)
    res = {"F": M["F"], "versions": {}}
    for key in M["m1"]:
        edge, sig, al = key
        nets = nets_w if al == "warp" else nets_on
        r = test_version(mice, M["m1"][key], M["shuf"][key], nets)
        r["within"] = test_within(mice, M["m1"][key], nets, D["prop"])
        res["versions"]["|".join(map(str, key))] = r
        a = r["across"]["K6_median"]
        print(f"\n== M1 {edge} sigma{sig} {al}:  beats shuffle {r['n_beat_shuffle']}/6   tangling " +
              " ".join(f"M{m} {v:.3f}" for m, v in r["tangling"].items()))
        print("   across (K6 median) r tr / untr / partial / tr without M97: " +
              "  ".join(f"{t[:5]} {a[t]['r_tr']:+.2f}/{a[t]['r_un']:+.2f}/{a[t]['partial']:+.2f}/{a[t]['r_tr_no97']:+.2f}"
                        for t, _, _ in ARCH))
        w = r["within"]
        print(f"   within: unit-split reliability {w['unit_split_reliability']:+.2f}, median splits beating random "
              f"{w['n_split_sig']}/18, influence r tr/partial " +
              "  ".join(f"{t[:5]} {w['influence_r'][t]['r_tr']:+.2f}/{w['influence_r'][t]['partial']:+.2f}" for t, _, _ in ARCH))
        print("   across partial over K x summary: " + "  ".join(
            f"{t[:5]} [{min(r['across'][v][t]['partial'] for v in r['across']):+.2f},"
            f"{max(r['across'][v][t]['partial'] for v in r['across']):+.2f}]" for t, _, _ in ARCH), flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    figure(res, mice)


def figure(res, mice):
    keys = list(res["versions"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    x = np.arange(len(keys))
    ax = axes[0]
    ax.bar(x, [res["versions"][k]["n_beat_shuffle"] for k in keys], color="#555")
    ax.set_ylabel("mice where M1 beats spike shuffle (of 6)")
    ax.set_title("M1 signal vs spike shuffle", loc="left", fontsize=10)
    ax2 = axes[1]
    ax2.bar(x, [res["versions"][k]["within"]["unit_split_reliability"] for k in keys], color="#2b8cbe")
    ax2.axhline(0, color="#333", lw=1)
    ax2.set_ylabel("unit-split reliability of reach influence (r)")
    ax2.set_title("Within-mouse: is M1's reach influence reproducible?", loc="left", fontsize=10)
    ax3 = axes[2]
    w = .15
    for i, (tag, lab, col) in enumerate(ARCH):
        ax3.bar(x + (i - 2) * w, [res["versions"][k]["across"]["K6_median"][tag]["partial"] for k in keys], w,
                color=col, label=lab)
    ax3.axhline(0, color="#333", lw=1)
    ax3.set_ylabel("across-mouse partial r | untrained (K6, median)")
    ax3.set_title("Across mice: what training adds", loc="left", fontsize=10)
    ax3.legend(fontsize=7, frameon=False)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=7)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2, axis="y")
    fig.suptitle("Rebuilt M1 (edge x smoothing sigma ms x alignment), delay 50", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"m1_rebuild.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
