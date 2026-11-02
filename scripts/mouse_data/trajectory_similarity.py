"""
trajectory_similarity.py
========================
Does M1's averaged trajectory actually RESEMBLE its own mouse's network, or do
all smooth reach trajectories simply look alike?

shared_rotation_figure.py shows that M1 and the networks rotate by a comparable
amount. That is a level comparison: two numbers, computed separately, that land
close. It says nothing about whether the two trajectories are the same shape.
This file compares them directly.

Method, per mouse and per system pair:
  1  take each system's trial-averaged trajectory in its own top-k PC space
  2  ALIGN them with Procrustes -- optimal rotation, reflection, scaling and
     translation. PC axes are arbitrary in sign and orientation, so an unaligned
     comparison would measure the arbitrary basis, not the shape.
  3  similarity = 1 - Procrustes disparity (1.0 = identical shape), plus the
     correlation of the two aligned trajectories over all timepoints

THE CONTROL IS THE WHOLE POINT. Compare M1 from mouse A against the network from
mouse B, for every A != B. If the matched pairs (A == B) are no better than the
mismatched ones, the resemblance is generic -- every smooth out-and-back reach
trajectory resembles every other -- and nothing about M1 corresponds to its own
model. The test is the rank of the matched similarity within its own row of
mismatched ones, combined across mice.

Also reported: the same comparison in 6 PCs via CCA, which asks whether the
subspaces align rather than whether the 2-D shapes do.

Outputs:
    trajectory_similarity.json
    figures_mouse_ephys/trajectory_similarity.png

Run:  cd scripts/mouse_data && conda run -n myosuite python trajectory_similarity.py
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import procrustes
from scipy.stats import pearsonr, wilcoxon
from sklearn.cross_decomposition import CCA

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_timecourse import ARCHS, MIN_REACHES      # noqa: E402
from reach_quality import keep_gids                     # noqa: E402
from m1_link_common import OUT as FIGDIR                # noqa: E402

SYS = ["kin"] + [t for t, _, _ in ARCHS]
LAB = {"kin": "kinematics", **{t: l for t, l, _ in ARCHS}}
COL = {"kin": "#999999", **{t: c for t, _, c in ARCHS}}
NPC_SHAPE, NPC_CCA = 2, 6
OUT = HERE / "trajectory_similarity.json"


def zscored(A):
    A = np.asarray(A, float)
    z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    return z - z.mean(0)


def avg_traj(Z, k):
    """(n,T,D) -> trial-averaged trajectory in its own top-k PCs, (T,k)."""
    X = Z.mean(0)
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return X @ Vt[:k].T


def shape_similarity(A, B):
    """Procrustes-aligned similarity of two (T,k) trajectories."""
    _, b_aligned, disparity = procrustes(A, B)
    a_std = (A - A.mean(0)) / np.linalg.norm(A - A.mean(0))
    r = pearsonr(a_std.ravel(), b_aligned.ravel())[0]
    return float(1 - disparity), float(r)


def cca_similarity(A, B, k=NPC_CCA):
    n = min(k, A.shape[1], B.shape[1])
    c = CCA(n_components=n, max_iter=1000)
    try:
        U, V = c.fit_transform(A, B)
    except Exception:
        return np.nan
    rs = [abs(pearsonr(U[:, i], V[:, i])[0]) for i in range(n)]
    return float(np.mean(rs))


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")

    shape, cca = {}, {}
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {})
                      if g in keep and g in al[m] and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        shape[m], cca[m] = {}, {}
        for sysk in ["m1"] + SYS:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            Z = np.stack([zscored(src[g][key]) for g in gids])
            shape[m][sysk] = avg_traj(Z, NPC_SHAPE)
            cca[m][sysk] = avg_traj(Z, NPC_CCA)
        print(f"   M{m:<5} {len(gids):>3} reaches")
    mice = sorted(shape, key=int)
    print(f"{len(mice)} mice\n")

    out = {"mice": mice, "matched": {}, "mismatched": {}, "test": {}}
    print(f"{'system':12s}{'matched':>10}{'mismatched':>12}{'delta':>9}"
          f"{'rank p':>9}{'CCA m':>8}{'CCA mm':>9}")
    for sysk in SYS:
        matched, mismatched, ranks = [], [], []
        cm, cmm = [], []
        for a in mice:
            s_self, _ = shape_similarity(shape[a]["m1"], shape[a][sysk])
            others = [shape_similarity(shape[a]["m1"], shape[b][sysk])[0]
                      for b in mice if b != a]
            matched.append(s_self)
            mismatched += others
            # where does the matched pair rank among the mismatched ones?
            ranks.append(float(np.mean([s_self > o for o in others])))
            cm.append(cca_similarity(cca[a]["m1"], cca[a][sysk]))
            cmm += [cca_similarity(cca[a]["m1"], cca[b][sysk])
                    for b in mice if b != a]
        matched = np.array(matched)
        mismatched = np.array(mismatched)
        try:
            _, p = wilcoxon(matched - np.median(mismatched))
        except Exception:
            p = np.nan
        out["matched"][sysk] = matched.tolist()
        out["mismatched"][sysk] = mismatched.tolist()
        out["test"][sysk] = dict(
            matched_mean=float(matched.mean()),
            mismatched_mean=float(mismatched.mean()),
            delta=float(matched.mean() - mismatched.mean()),
            mean_rank=float(np.mean(ranks)), p_wilcoxon=float(p),
            cca_matched=float(np.nanmean(cm)), cca_mismatched=float(np.nanmean(cmm)))
        t = out["test"][sysk]
        print(f"{LAB[sysk]:12s}{t['matched_mean']:>10.3f}"
              f"{t['mismatched_mean']:>12.3f}{t['delta']:>+9.3f}"
              f"{t['mean_rank']:>9.2f}{t['cca_matched']:>8.2f}"
              f"{t['cca_mismatched']:>9.2f}")

    print("\nmean_rank is the fraction of mismatched pairs the matched pair beats.")
    print("0.50 = M1 resembles another mouse's network exactly as well as its own.")
    figure(out, mice)
    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


def figure(out, mice):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2),
                             gridspec_kw={"width_ratios": [1.3, 1, 1]})

    # (a) matched vs mismatched distributions
    ax = axes[0]
    for si, sysk in enumerate(SYS):
        mm = np.array(out["mismatched"][sysk])
        ma = np.array(out["matched"][sysk])
        jit = np.random.default_rng(0).uniform(-.16, .16, len(mm))
        ax.scatter(si + jit, mm, s=14, color="#c9ced4", lw=0, zorder=2)
        jit2 = np.linspace(-.16, .16, len(ma))
        ax.scatter(si + jit2, ma, s=62, color=COL[sysk], lw=0, zorder=4)
        ax.plot([si - .3, si + .3], [mm.mean()] * 2, color="#888", lw=2, zorder=3)
        ax.plot([si - .3, si + .3], [ma.mean()] * 2, color="#111", lw=2.6, zorder=5)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9.5)
    ax.set_ylabel("shape similarity to M1\n(1 − Procrustes disparity)", fontsize=9.5)
    ax.set_title("coloured = M1 vs its OWN mouse's system\n"
                 "grey = M1 vs another mouse's system", fontsize=10.5)

    # (b) mean rank
    ax = axes[1]
    for si, sysk in enumerate(SYS):
        t = out["test"][sysk]
        ax.bar(si, t["mean_rank"], color=COL[sysk], width=.62, zorder=3)
        ax.text(si, t["mean_rank"] + .02, f"{t['mean_rank']:.2f}", ha="center",
                fontsize=9.5)
    ax.axhline(.5, color="#c0392b", lw=1.4, ls="--")
    ax.text(len(SYS) - .5, .515, "chance", fontsize=9, color="#c0392b", ha="right")
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9.5, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of mismatched pairs beaten", fontsize=9.5)
    ax.set_title("Does M1 prefer its own mouse's model?", fontsize=10.5)

    # (c) CCA in 6 PCs
    ax = axes[2]
    for si, sysk in enumerate(SYS):
        t = out["test"][sysk]
        ax.scatter(si - .13, t["cca_matched"], s=90, color=COL[sysk], lw=0, zorder=4)
        ax.scatter(si + .13, t["cca_mismatched"], s=90, facecolor="none",
                   edgecolor=COL[sysk], lw=1.6, zorder=4)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9.5, rotation=20)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("mean canonical correlation (6 PCs)", fontsize=9.5)
    ax.set_title("subspace alignment\nfilled = own mouse, open = other mice",
                 fontsize=10.5)

    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8.5)
    fig.suptitle("Is M1's averaged trajectory similar to its OWN network, or do all "
                 "reach trajectories look alike?\n"
                 "trial-averaged trajectories, Procrustes-aligned · the grey cloud "
                 "is the mouse-swap control", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"trajectory_similarity.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print("Saved trajectory_similarity.png/.svg")


if __name__ == "__main__":
    main()
