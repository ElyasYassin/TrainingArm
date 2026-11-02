"""
within_mouse_split.py
=====================
Within-mouse correspondence of tangling, delay 50: when a subset of a mouse's
reaches gives a more (less) tangled M1 average, does the same subset give a
more (less) tangled network average? Mouse identity is held fixed, so the
between-mouse input differences that drove the across-mouse r drop out.

Tangling as everywhere: reach-averaged trajectory over the subset (onset +
1/3 s, 50 points), Russo Q, eps = ALPHA x variance, top K PCs, summary over t;
M1 raw smoothed Hz (soft-normalised as a variant), everything else
range-normalised. Log tangling throughout.

  A  property splits  per mouse, median split by peak hand speed, reach
                      amplitude, mean muscle activation; delta = log T(high) -
                      log T(low). M1 delta against 1000 random half-splits
                      (is the split effect real?), and sign agreement of M1
                      vs network deltas.
  B  reach influence  per reach, L = log T(all) - log T(all but this reach):
                      how much the reach raises the average's tangling.
                      Correlation of L(M1) vs L(network) over reaches, z-scored
                      within mouse and pooled (203 reaches, 6 mice); p by
                      permuting reach labels within mouse. Partial r
                      controlling for the untrained twin's L (what training
                      adds), and for the kinematics' L (what the input gives).
                      Reliability of L(M1): split M1 units in two halves, r of
                      L between halves.
  C  robustness       B over K 3/6/10 x median/p90 x M1 raw/soft.

Networks: delay 50 (fb50only), 5 architectures x 5 seeds, trained and
untrained (same initial weights, no training).

Output: within_mouse_split.json, figures_mouse_ephys/within_mouse_split.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python within_mouse_split.py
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, CONDS, inputs_for, rangenorm         # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from metrics_vs_untrained import SEEDS as ALL_SEEDS, UNTR              # noqa: E402
from delay50_corr_scatter import ARCH                                  # noqa: E402

COND = "fb50only"
PREFIX = {c: p for c, p, _ in CONDS}
SEEDS = ALL_SEEDS[:5]
N_RAND, N_PERM, N_UNITSPLIT = 1000, 2000, 20
DEFAULT = (6, 0.1, "median", "raw")
VARIANTS = [(k, 0.1, s, n) for k in (3, 6, 10) for s in ("median", "p90") for n in ("raw", "soft")]
CACHE = HERE / "within_mouse_split_cache.pkl"
OUT = HERE / "within_mouse_split.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(7)


# ------------------------------------------------------------------ data
def build():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    mice = sorted(json.load(open(HERE / "reach_all_metrics.json"))["points"], key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {}))
            for m in mice}
    del al, wk
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    D = {"mice": mice, "gids": gids, "sys": {}, "prop": {}}
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    D["sys"]["kinematics"] = {m: np.stack([resample(bm[m][g][2]) for g in gids[m]]) for m in mice}
    D["sys"]["muscles"] = {m: np.stack([resample(bm[m][g][1]) for g in gids[m]]) for m in mice}
    for m in mice:
        hand = [bm[m][g][2][:, 12:15] for g in gids[m]]                # hand x, y, z
        D["prop"][m] = {
            "peak speed": np.array([np.max(np.linalg.norm(np.diff(h, axis=0), axis=1)) for h in hand]),
            "amplitude": np.array([np.max(np.linalg.norm(h - h[0], axis=1)) for h in hand]),
            "muscle drive": np.array([bm[m][g][1].mean() for g in gids[m]])}
    D["sys"]["M1"] = {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        D["sys"]["M1"][m] = np.stack([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku]
                                      for C in Cs]).astype(np.float32)
        print(f"   M{m}: {len(gids[m])} reaches, {len(ku)} units", flush=True)
    for tag, _, _ in ARCH:
        for trained in (True, False):
            t = tag if trained else UNTR.get(tag, tag)
            key = f"{tag}|{'trained' if trained else 'untrained'}"
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                U0, _ = inputs_for(COND, Xm[mice[0]][:1])
                n = CLS[t](U0.shape[-1], Mo).to(DEVICE)
                if trained:
                    n.load_state_dict(torch.load(HERE / f"{PREFIX[COND]}_{t}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                n.eval()
                D["sys"].setdefault(f"{key}|{s}", {})
                for m in mice:
                    U, off = inputs_for(COND, Xm[m])
                    with torch.no_grad():
                        Ut = torch.from_numpy(U).to(DEVICE)
                        H = (n._hidden(Ut) if t == "mlp" else n.rnn(Ut)[0]).cpu().numpy()[:, off:]
                    D["sys"][f"{key}|{s}"][m] = np.stack([resample(h) for h in H]).astype(np.float32)
        print(f"   {tag} done", flush=True)
    pickle.dump(D, open(CACHE, "wb"))
    return D


# ------------------------------------------------------------------ tangling of a subset
def norm_of(name, variant):
    if name == "M1":
        return (lambda A: A) if variant[3] == "raw" else (lambda A: rangenorm(A, 5.0))
    return rangenorm


def logT(R, idx, name, variant):
    A = norm_of(name, variant)(R[idx].mean(0))
    return np.log(tangling(A, variant[0], variant[1], variant[2]))


def influence(R, name, variant):
    n = len(R)
    full = logT(R, np.arange(n), name, variant)
    return np.array([full - logT(R, np.delete(np.arange(n), i), name, variant) for i in range(n)])


def zwithin(L, mice):
    return np.concatenate([(L[m] - L[m].mean()) / (L[m].std() + 1e-12) for m in mice])


def resid(y, x):
    b = np.dot(x, y) / np.dot(x, x)
    return y - b * x


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------ analyses
def analysis_A(D):
    mice, V = D["mice"], DEFAULT
    out = {}
    for prop in ("peak speed", "amplitude", "muscle drive"):
        rows = {}
        for m in mice:
            v = D["prop"][m][prop]
            o = np.argsort(v)
            h = len(o) // 2
            lo, hi = o[:h], o[-h:]
            d = lambda name: logT(D["sys"][name][m], hi, name, V) - logT(D["sys"][name][m], lo, name, V)  # noqa: E731
            dm1 = d("M1")
            null = []
            R = D["sys"]["M1"][m]
            for _ in range(N_RAND):
                p = rng.permutation(len(R))
                null.append(logT(R, p[:h], "M1", V) - logT(R, p[h:2 * h], "M1", V))
            null = np.array(null)
            rows[m] = dict(M1=float(dm1), M1_p=float((1 + np.sum(np.abs(null) >= abs(dm1))) / (1 + N_RAND)),
                           kinematics=float(d("kinematics")), muscles=float(d("muscles")),
                           nets={f"{tag}|{tr}": [float(d(f"{tag}|{tr}|{s}")) for s in SEEDS]
                                 for tag, _, _ in ARCH for tr in ("trained", "untrained")})
        out[prop] = rows
    return out


def analysis_B(D, variant, with_units=False):
    mice = D["mice"]
    L = {name: {m: influence(D["sys"][name][m], name, variant) for m in mice}
         for name in D["sys"] if "|" not in name or name.split("|")[-1] in map(str, SEEDS)}
    Z = {name: zwithin(L[name], mice) for name in L}
    y = Z["M1"]
    sizes = [len(L["M1"][m]) for m in mice]
    starts = np.cumsum([0] + sizes)

    def perm_y():
        yp = y.copy()
        for a, b in zip(starts[:-1], starts[1:]):
            yp[a:b] = rng.permutation(yp[a:b])
        return yp
    perms = np.stack([perm_y() for _ in range(N_PERM)])

    def stat(xs, yy):                          # mean r over seeds
        return np.mean([corr(x, yy) for x in xs])

    def pval(obs, xs):
        null = np.array([np.mean([np.dot(x - x.mean(), yp - yp.mean()) /
                                  (np.linalg.norm(x - x.mean()) * np.linalg.norm(yp - yp.mean()))
                                  for x in xs]) for yp in perms])
        return float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + N_PERM))

    res = {"variant": list(variant), "ref": {}, "arch": {}}
    for ref in ("kinematics", "muscles"):
        r = corr(Z[ref], y)
        res["ref"][ref] = dict(r=r, p=pval(r, [Z[ref]]))
    for tag, _, _ in ARCH:
        tr = [Z[f"{tag}|trained|{s}"] for s in SEEDS]
        un = [Z[f"{tag}|untrained|{s}"] for s in SEEDS]
        part_u = [resid(a, b) for a, b in zip(tr, un)]
        part_k = [resid(a, Z["kinematics"]) for a in tr]
        y_k = resid(y, Z["kinematics"])
        d = dict(r_tr=stat(tr, y), r_un=stat(un, y),
                 partial_untr=stat(part_u, y), partial_kin=stat(part_k, y_k),
                 r_tr_seeds=[corr(x, y) for x in tr])
        if variant == DEFAULT:
            d["p_tr"], d["p_un"], d["p_partial_untr"] = pval(d["r_tr"], tr), pval(d["r_un"], un), pval(d["partial_untr"], part_u)
        res["arch"][tag] = d
    if with_units:
        rel = []
        for _ in range(N_UNITSPLIT):
            La, Lb = {}, {}
            for m in mice:
                R = D["sys"]["M1"][m]
                u = rng.permutation(R.shape[-1])
                h = len(u) // 2
                La[m] = influence(R[..., u[:h]], "M1", variant)
                Lb[m] = influence(R[..., u[h:]], "M1", variant)
            rel.append(corr(zwithin(La, mice), zwithin(Lb, mice)))
        res["M1_unit_split_reliability"] = dict(mean=float(np.mean(rel)), lo=float(np.min(rel)), hi=float(np.max(rel)))
    return res, Z


# ------------------------------------------------------------------ report / figure
def report(A, B, C):
    print("\nA  median splits, delta = log T(high half) - log T(low half), default variant")
    for prop, rows in A.items():
        print(f"\n  {prop}")
        print(f"   {'mouse':6s}{'M1':>8}{'p(rand)':>9}{'kin':>8}" + "".join(f"{lab[:9]:>11}" for _, lab, _ in ARCH))
        for m, r in rows.items():
            print(f"   M{m:5s}{r['M1']:+8.2f}{r['M1_p']:9.3f}{r['kinematics']:+8.2f}" +
                  "".join(f"{np.mean(r['nets'][f'{tag}|trained']):+11.2f}" for tag, _, _ in ARCH))
        for tag, lab, _ in ARCH:
            agree = [np.mean([np.sign(x) == np.sign(r["M1"]) for x in r["nets"][f"{tag}|trained"]]) for r in rows.values()]
            agree_u = [np.mean([np.sign(x) == np.sign(r["M1"]) for x in r["nets"][f"{tag}|untrained"]]) for r in rows.values()]
            print(f"     {lab:12s} sign agrees with M1: trained {np.mean(agree):.2f}, untrained {np.mean(agree_u):.2f}")
    print("\nB  reach influence on the average's tangling, pooled within-mouse z (default variant)")
    print(f"   M1 unit-split reliability r = {B['M1_unit_split_reliability']['mean']:+.2f} "
          f"[{B['M1_unit_split_reliability']['lo']:+.2f}, {B['M1_unit_split_reliability']['hi']:+.2f}]")
    for ref, d in B["ref"].items():
        print(f"   {ref:12s} r vs M1 {d['r']:+.3f} (p {d['p']:.3f})")
    print(f"   {'':12s}{'r trained':>14}{'r untrained':>14}{'partial|untr':>15}{'partial|kin':>13}")
    for tag, lab, _ in ARCH:
        d = B["arch"][tag]
        print(f"   {lab:12s}{d['r_tr']:+8.3f} p{d['p_tr']:.3f}{d['r_un']:+8.3f} p{d['p_un']:.3f}"
              f"{d['partial_untr']:+9.3f} p{d['p_partial_untr']:.3f}{d['partial_kin']:+11.3f}")
    print("\nC  robustness of B: mean r trained / partial|untrained per variant")
    for v in C:
        print(f"   K{v['variant'][0]:<2} {v['variant'][2]:6s} M1 {v['variant'][3]:4s} " +
              "  ".join(f"{tag[:5]} {v['arch'][tag]['r_tr']:+.2f}/{v['arch'][tag]['partial_untr']:+.2f}"
                        for tag, _, _ in ARCH))


def figure(D, A, B, Z):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    props = list(A)
    for i, prop in enumerate(props):
        for j, m in enumerate(D["mice"]):
            r = A[prop][m]
            x = i + (j - 2.5) * .1
            ax.scatter(x, r["M1"], color="k", s=30, zorder=4, marker="o" if r["M1_p"] < .05 else "x")
            for tag, _, col in ARCH:
                ax.scatter([x] * len(SEEDS), r["nets"][f"{tag}|trained"], color=col, s=8, alpha=.6)
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(range(len(props)))
    ax.set_xticklabels(props)
    ax.set_ylabel("log T(high half) - log T(low half)")
    ax.set_title("A  median splits within mouse\nblack = M1 (o: beats random split, x: not), colour = nets", fontsize=10, loc="left")
    ax = axes[1]
    y = Z["M1"]
    for tag, lab, col in ARCH[2:3] + ARCH[4:5]:
        x = np.mean([Z[f"{tag}|trained|{s}"] for s in SEEDS], 0)
        ax.scatter(x, y, s=10, color=col, alpha=.6, label=f"{lab} r={B['arch'][tag]['r_tr']:+.2f}")
    ax.set_xlabel("network reach influence (z within mouse, mean of 5 seeds)")
    ax.set_ylabel("M1 reach influence (z within mouse)")
    ax.set_title("B  does a reach raise tangling in both?", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[2]
    w = .25
    for i, (tag, lab, col) in enumerate(ARCH):
        d = B["arch"][tag]
        ax.bar(i - w, d["r_un"], w, color="white", edgecolor=col, label="untrained" if i == 0 else None)
        ax.bar(i, d["r_tr"], w, color=col, label="trained" if i == 0 else None)
        ax.bar(i + w, d["partial_untr"], w, color=col, alpha=.4, hatch="//", label="partial | untrained" if i == 0 else None)
        ax.scatter([i] * len(SEEDS), d["r_tr_seeds"], color="k", s=8, zorder=5)
    ax.axhline(B["ref"]["kinematics"]["r"], color="#888", ls="--", lw=1, label="kinematics")
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=9)
    ax.set_ylabel("r with M1 (203 reaches, within mouse)")
    ax.set_title("B  correlation of reach influence with M1", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.suptitle("Delay 50, within-mouse tangling correspondence (mouse identity held fixed)", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"within_mouse_split.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    D = build()
    A = analysis_A(D)
    B, Z = analysis_B(D, DEFAULT, with_units=True)
    C = [analysis_B(D, v)[0] for v in VARIANTS]
    json.dump({"A": A, "B": B, "C": C, "mice": D["mice"], "seeds": SEEDS}, OUT.open("w"), indent=1)
    report(A, B, C)
    figure(D, A, B, Z)


if __name__ == "__main__":
    main()
