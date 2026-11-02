"""
m1_between_mouse_reliability.py
===============================
Is M1's between-mouse variation in tangling real, or mostly sampling noise?
If the 6-mouse ranking of M1 tangling isn't reproducible, no network can
correlate with it, however it is built -- so this sets the ceiling for every
across-mouse M1 <-> network test.

Tangling as everywhere (success_vs_fail.py default): reach-averaged trajectory
(onset + 1/3 s, 50 points), Russo Q, K 6, eps 0.1, median; M1 raw Hz, other
systems range-normalised; log tangling. Delay 50, v2 reaches, 6 mice.

  A  reach split-half   each mouse's reaches split in two random halves; the
                        6-mouse log-T vector of half 1 vs half 2 (Spearman,
                        Pearson), 1000 splits, Spearman-Brown to full data.
                        M1, kinematics, muscles, delay-50 GRU+lin trained and
                        untrained (mean log T over 5 seeds).
  B  unit split-half    M1 only: units split in two halves, all reaches.
  C  bootstrap          reaches resampled with replacement (1000x): per-mouse
                        95% CI; reliability = 1 - mean bootstrap variance /
                        observed between-mouse variance; share of the 15
                        mouse pairs ordered the same way in >= 95% of draws.
  D  noise-matched      every mouse subsampled to the smallest reach count and
                        unit count (500 draws): does the ranking survive?
  E  vs data quality    per-mouse split-half reliability of the averaged
                        population trajectory; Spearman with M1 log T, full and
                        noise-matched.
  F  ceiling            attainable network<->M1 r = sqrt(rel_M1 x rel_net), vs
                        the r needed for p < .05 at n = 6 (and 5 without M97),
                        and the power to detect it.

Everything is repeated without M97 (aborted reaches only, see m1-explore-nature).

Output: m1_between_mouse_reliability.json, figures_mouse_ephys/m1_between_mouse_reliability.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python m1_between_mouse_reliability.py
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr, t as tdist, norm as zdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import rangenorm                                 # noqa: E402

V = (6, 0.1, "median")
N_SPLIT, N_BOOT, N_SUB, N_REL = 1000, 1000, 500, 200
SEEDS = [42, 1, 7, 123, 2024]
OUT = HERE / "m1_between_mouse_reliability.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(5)


def logT(A, name):
    return float(np.log(tangling(A if name == "M1" else rangenorm(A), *V)))


def sys_logT(S, name, m, idx, units=None):
    """mean log T over the arrays making up a system (5 seeds for nets)."""
    vals = []
    for R in S[name]:
        X = R[m][idx]
        if units is not None:
            X = X[:, :, units]
        vals.append(logT(X.mean(0), name))
    return float(np.mean(vals))


def sb(r):
    return 2 * r / (1 + r) if r > -1 else r


def r_crit(n, alpha=.05):
    tc = tdist.isf(alpha / 2, n - 2)
    return float(tc / np.sqrt(n - 2 + tc ** 2))


def power(rho, n, alpha=.05):
    """P(observed r beyond r_crit | true rho), Fisher z approximation, two-sided."""
    if rho <= 0:
        return float(alpha)
    se = 1 / np.sqrt(n - 3)
    z0, zc = np.arctanh(min(rho, .999)), np.arctanh(r_crit(n, alpha))
    return float(zdist.sf((zc - z0) / se) + zdist.cdf((-zc - z0) / se))


def analyse(S, mice, names):
    res = {}
    n = {m: len(S["M1"][0][m]) for m in mice}
    u = {m: S["M1"][0][m].shape[-1] for m in mice}
    full = {nm: {m: sys_logT(S, nm, m, np.arange(n[m])) for m in mice} for nm in names}
    res["full"] = full

    # A reach split-half
    A = {}
    for nm in names:
        sp, pe = [], []
        for _ in range(N_SPLIT):
            h1, h2 = [], []
            for m in mice:
                p = rng.permutation(n[m])
                h = n[m] // 2
                h1.append(sys_logT(S, nm, m, p[:h]))
                h2.append(sys_logT(S, nm, m, p[h:2 * h]))
            sp.append(spearmanr(h1, h2)[0])
            pe.append(pearsonr(h1, h2)[0])
        A[nm] = dict(spearman_half=float(np.median(sp)), pearson_half=float(np.median(pe)),
                     pearson_half_ci=[float(np.percentile(pe, 2.5)), float(np.percentile(pe, 97.5))],
                     spearman_full_sb=float(sb(np.median(sp))), pearson_full_sb=float(sb(np.median(pe))))
    res["A_reach_split"] = A

    # B unit split-half (M1)
    sp, pe = [], []
    for _ in range(N_SPLIT // 2):
        h1, h2 = [], []
        for m in mice:
            p = rng.permutation(u[m])
            h = u[m] // 2
            h1.append(sys_logT(S, "M1", m, np.arange(n[m]), p[:h]))
            h2.append(sys_logT(S, "M1", m, np.arange(n[m]), p[h:2 * h]))
        sp.append(spearmanr(h1, h2)[0])
        pe.append(pearsonr(h1, h2)[0])
    res["B_unit_split"] = dict(spearman_half=float(np.median(sp)), pearson_half=float(np.median(pe)),
                               pearson_full_sb=float(sb(np.median(pe))))

    # C bootstrap
    C = {}
    for nm in names:
        boot = {m: np.array([sys_logT(S, nm, m, rng.integers(0, n[m], n[m])) for _ in range(N_BOOT // (5 if "|" in nm else 1))])
                for m in mice}
        obs = np.array([full[nm][m] for m in mice])
        bvar = np.mean([boot[m].var() for m in mice])
        stable = 0
        for a, b in combinations(mice, 2):
            k = min(len(boot[a]), len(boot[b]))
            frac = np.mean(boot[a][:k] > boot[b][:k])
            stable += frac >= .95 or frac <= .05
        C[nm] = dict(ci={m: [float(np.percentile(boot[m], 2.5)), float(np.percentile(boot[m], 97.5))] for m in mice},
                     boot_sd={m: float(boot[m].std()) for m in mice},
                     reliability=float(1 - bvar / obs.var(ddof=1)),
                     stable_pairs=int(stable), n_pairs=len(list(combinations(mice, 2))))
    res["C_bootstrap"] = C

    # D noise-matched (M1)
    nmin, umin = min(n.values()), min(u.values())
    sub = {m: float(np.mean([sys_logT(S, "M1", m, rng.choice(n[m], nmin, replace=False),
                                      rng.choice(u[m], umin, replace=False)) for _ in range(N_SUB)]))
           for m in mice}
    fv, sv = [full["M1"][m] for m in mice], [sub[m] for m in mice]
    res["D_noise_matched"] = dict(n_reaches=int(nmin), n_units=int(umin), logT=sub,
                                  spearman_vs_full=float(spearmanr(fv, sv)[0]),
                                  range_full=float(np.ptp(fv)), range_matched=float(np.ptp(sv)))

    # E data quality: split-half reliability of the averaged population trajectory
    rel = {}
    for m in mice:
        R = S["M1"][0][m]
        rs = []
        for _ in range(N_REL):
            p = rng.permutation(n[m])
            h = n[m] // 2
            a, b = R[p[:h]].mean(0), R[p[h:2 * h]].mean(0)
            a, b = (a - a.mean(0)).ravel(), (b - b.mean(0)).ravel()
            rs.append(np.corrcoef(a, b)[0, 1])
        rel[m] = float(sb(np.median(rs)))
    rv = [rel[m] for m in mice]
    res["E_quality"] = dict(reliability=rel,
                            spearman_full=float(spearmanr(rv, fv)[0]), p_full=float(spearmanr(rv, fv)[1]),
                            spearman_matched=float(spearmanr(rv, sv)[0]), p_matched=float(spearmanr(rv, sv)[1]))

    # F ceiling
    k = len(mice)
    rm1 = max(A["M1"]["pearson_full_sb"], 0)
    F = {"n_mice": k, "r_crit": r_crit(k), "rel_M1": rm1}
    for nm in names:
        if nm == "M1":
            continue
        ceil = float(np.sqrt(rm1 * max(A[nm]["pearson_full_sb"], 0)))
        F[nm] = dict(ceiling=ceil, power_at_ceiling=power(ceil, k))
    res["F_ceiling"] = F
    return res


def main():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    S = {"M1": [D["sys"]["M1"]], "kinematics": [D["sys"]["kinematics"]], "muscles": [D["sys"]["muscles"]],
         "GRU+lin|trained": [D["sys"][f"gru_linear|trained|{s}"] for s in SEEDS],
         "GRU+lin|untrained": [D["sys"][f"gru_linear|untrained|{s}"] for s in SEEDS]}
    names = list(S)
    out = {}
    for label, mice in [("6 mice", D["mice"]), ("without M97", [m for m in D["mice"] if m != "97"])]:
        print(f"== {label}", flush=True)
        out[label] = analyse(S, mice, names)
    json.dump(out, OUT.open("w"), indent=1)
    report(out)
    figure(out)


def report(out):
    for label, r in out.items():
        print(f"\n=========== {label}")
        print(" M1 log T per mouse:", {m: round(v, 2) for m, v in r["full"]["M1"].items()})
        print("\n A  reach split-half of the across-mouse log-T vector (median over splits)")
        for nm, a in r["A_reach_split"].items():
            print(f"   {nm:18s} Spearman half {a['spearman_half']:+.2f}  Pearson half {a['pearson_half']:+.2f} "
                  f"[{a['pearson_half_ci'][0]:+.2f}, {a['pearson_half_ci'][1]:+.2f}]  -> full (SB) {a['pearson_full_sb']:+.2f}")
        b = r["B_unit_split"]
        print(f"\n B  M1 unit split-half: Spearman {b['spearman_half']:+.2f}  Pearson {b['pearson_half']:+.2f}"
              f" -> full (SB) {b['pearson_full_sb']:+.2f}")
        print("\n C  bootstrap over reaches")
        for nm, c in r["C_bootstrap"].items():
            print(f"   {nm:18s} reliability {c['reliability']:+.2f}   stable mouse pairs {c['stable_pairs']}/{c['n_pairs']}")
        print("   M1 95% CIs:", {m: [round(x, 2) for x in v] for m, v in r["C_bootstrap"]["M1"]["ci"].items()})
        d = r["D_noise_matched"]
        print(f"\n D  noise-matched ({d['n_reaches']} reaches, {d['n_units']} units): "
              f"Spearman vs full {d['spearman_vs_full']:+.2f}; range of log T {d['range_full']:.2f} -> {d['range_matched']:.2f}")
        print("   ", {m: round(v, 2) for m, v in d["logT"].items()})
        e = r["E_quality"]
        print(f"\n E  population split-half reliability {({m: round(v, 2) for m, v in e['reliability'].items()})}")
        print(f"    rho(reliability, M1 log T): full {e['spearman_full']:+.2f} (p {e['p_full']:.2f}), "
              f"noise-matched {e['spearman_matched']:+.2f} (p {e['p_matched']:.2f})")
        f = r["F_ceiling"]
        print(f"\n F  n = {f['n_mice']}: r needed for p<.05 = {f['r_crit']:.2f}; M1 reliability {f['rel_M1']:.2f}")
        for nm, v in f.items():
            if isinstance(v, dict):
                print(f"   {nm:18s} max attainable r {v['ceiling']:.2f}   power at that r {v['power_at_ceiling']:.2f}")


def figure(out):
    r = out["6 mice"]
    mice = list(r["full"]["M1"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    ci = r["C_bootstrap"]["M1"]["ci"]
    for i, m in enumerate(mice):
        ax.plot([i, i], ci[m], color="k", lw=2)
        ax.plot(i, r["full"]["M1"][m], "o", color="k", label="all reaches" if i == 0 else None)
        ax.plot(i + .15, r["D_noise_matched"]["logT"][m], "s", color="#d1660d",
                label=f"noise-matched ({r['D_noise_matched']['n_reaches']} reaches, "
                      f"{r['D_noise_matched']['n_units']} units)" if i == 0 else None)
    ax.set_xticks(range(len(mice)))
    ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("M1 log tangling (95% bootstrap CI)")
    ax.set_title("M1 tangling per mouse", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    names = list(r["A_reach_split"])
    for j, label in enumerate(out):
        A = out[label]["A_reach_split"]
        x = np.arange(len(names)) + (j - .5) * .3
        ax.bar(x, [A[nm]["pearson_full_sb"] for nm in names], .28, color=["#333", "#aaa"][j], label=label)
    ax.axhline(r["F_ceiling"]["r_crit"], color="r", ls="--", lw=1, label=f"r for p<.05, n=6 ({r['F_ceiling']['r_crit']:.2f})")
    ax.axhline(0, color="#888", lw=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([nm.replace("|", "\n") for nm in names], fontsize=8)
    ax.set_ylabel("between-mouse reliability (split-half, SB)")
    ax.set_title("Is the across-mouse ranking reproducible?", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    e = r["E_quality"]
    for m in mice:
        ax.plot(e["reliability"][m], r["full"]["M1"][m], "o", color="k")
        ax.plot(e["reliability"][m], r["D_noise_matched"]["logT"][m], "s", color="#d1660d")
        ax.annotate(f"M{m}", (e["reliability"][m], r["full"]["M1"][m]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel("population split-half reliability")
    ax.set_ylabel("M1 log tangling")
    ax.set_title(f"Tangling vs data quality  ρ full {e['spearman_full']:+.2f}, matched {e['spearman_matched']:+.2f}",
                 loc="left", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"m1_between_mouse_reliability.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
