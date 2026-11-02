"""
similarity_power_check.py
=========================
Does the mouse-swap control in trajectory_similarity.py have any power?

That analysis found M1 resembles another mouse's network about as well as its
own, and concluded the resemblance is generic. But every mouse performs the same
single-direction reach, so there may be no mouse-specific signature in the
behaviour for anything to match. If so the swap test is unpassable in principle
and M1's failure says nothing.

This file measures the ceiling directly.

  1  BEHAVIOURAL IDIOSYNCRASY. How similar are two different mice's averaged
     kinematic trajectories? If kin(A) vs kin(B) is already ~1.0 the mice are
     behaviourally interchangeable and no mouse-specific test can work.

  2  THE POSITIVE CONTROL. Each network is driven by ITS OWN mouse's kinematics,
     so model(A) must resemble kin(A) more than kin(B) -- by construction. If
     that comparison is also at chance, the swap test has no power and nothing
     can be concluded from M1 failing it. If it is well above chance, the test
     works and M1's failure is informative.

  3  M1 vs its own mouse's kinematics, the same way, for reference.

Similarity is 1 - Procrustes disparity on trial-averaged trajectories in 2 PCs,
identical to trajectory_similarity.py.

Outputs:
    similarity_power_check.json
    figures_mouse_ephys/similarity_power_check.png

Run:  cd scripts/mouse_data && conda run -n myosuite python similarity_power_check.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_timecourse import ARCHS, MIN_REACHES          # noqa: E402
from reach_quality import keep_gids                         # noqa: E402
from trajectory_similarity import (zscored, avg_traj,       # noqa: E402
                                   shape_similarity, NPC_SHAPE)
from m1_link_common import OUT as FIGDIR                    # noqa: E402

PROBES = [("m1", "M1", "#111111")] + [(t, l, c) for t, l, c in ARCHS]
OUT = HERE / "similarity_power_check.json"


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")

    traj = {}
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {})
                      if g in keep and g in al[m] and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        traj[m] = {}
        for sysk in ["m1", "kin"] + [t for t, _, _ in ARCHS]:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            Z = np.stack([zscored(src[g][key]) for g in gids])
            traj[m][sysk] = avg_traj(Z, NPC_SHAPE)
    mice = sorted(traj, key=int)
    print(f"{len(mice)} mice\n")

    out = {"mice": mice}

    # ---- 1. how different are the mice behaviourally? ---------------------
    kk = [shape_similarity(traj[a]["kin"], traj[b]["kin"])[0]
          for i, a in enumerate(mice) for b in mice[i + 1:]]
    out["kin_vs_kin"] = dict(mean=float(np.mean(kk)), min=float(np.min(kk)),
                             max=float(np.max(kk)), n=len(kk), values=kk)
    print(f"{'='*72}\n1. BEHAVIOURAL IDIOSYNCRASY — kin(A) vs kin(B), "
          f"{len(kk)} mouse pairs\n{'='*72}")
    print(f"   mean {np.mean(kk):.3f}   range {np.min(kk):.3f} – {np.max(kk):.3f}")
    print("   1.00 would mean the mice are behaviourally interchangeable.\n")

    # ---- 2/3. probe vs its own mouse's kinematics -------------------------
    print(f"{'='*72}\n2. DOES EACH SYSTEM MATCH ITS OWN MOUSE'S KINEMATICS?"
          f"\n{'='*72}")
    print(f"  {'probe':10s}{'matched':>10}{'mismatched':>12}{'delta':>9}"
          f"{'rank':>8}  (rank 0.50 = chance)")
    out["probe"] = {}
    for tag, lab, _ in PROBES:
        matched, mismatched, ranks = [], [], []
        for a in mice:
            s_self = shape_similarity(traj[a][tag], traj[a]["kin"])[0]
            others = [shape_similarity(traj[a][tag], traj[b]["kin"])[0]
                      for b in mice if b != a]
            matched.append(s_self)
            mismatched += others
            ranks.append(float(np.mean([s_self > o for o in others])))
        out["probe"][tag] = dict(
            matched=matched, mismatched=mismatched,
            matched_mean=float(np.mean(matched)),
            mismatched_mean=float(np.mean(mismatched)),
            delta=float(np.mean(matched) - np.mean(mismatched)),
            mean_rank=float(np.mean(ranks)), ranks=ranks)
        p = out["probe"][tag]
        print(f"  {lab:10s}{p['matched_mean']:>10.3f}{p['mismatched_mean']:>12.3f}"
              f"{p['delta']:>+9.3f}{p['mean_rank']:>8.2f}")

    figure(out, mice)
    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


def figure(out, mice):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2),
                             gridspec_kw={"width_ratios": [.85, 1.35, 1]})

    # (a) behavioural idiosyncrasy
    ax = axes[0]
    kk = np.array(out["kin_vs_kin"]["values"])
    ax.hist(kk, bins=12, color="#999999", alpha=.85)
    ax.axvline(kk.mean(), color="#111", lw=2.2)
    ax.set_xlabel("kin(A) vs kin(B) shape similarity", fontsize=9.5)
    ax.set_ylabel("mouse pairs", fontsize=9.5)
    ax.set_title(f"How interchangeable are the mice?\n"
                 f"mean {kk.mean():.2f} over {len(kk)} pairs — "
                 "1.00 would mean identical", fontsize=10.5)

    # (b) matched vs mismatched per probe
    ax = axes[1]
    for si, (tag, lab, col) in enumerate(PROBES):
        p = out["probe"][tag]
        mm = np.array(p["mismatched"]); ma = np.array(p["matched"])
        jit = np.random.default_rng(0).uniform(-.16, .16, len(mm))
        ax.scatter(si + jit, mm, s=13, color="#c9ced4", lw=0, zorder=2)
        ax.scatter(si + np.linspace(-.16, .16, len(ma)), ma, s=60, color=col,
                   lw=0, zorder=4)
        ax.plot([si - .3, si + .3], [mm.mean()] * 2, color="#888", lw=2, zorder=3)
        ax.plot([si - .3, si + .3], [ma.mean()] * 2, color="#111", lw=2.6, zorder=5)
    ax.set_xticks(range(len(PROBES)))
    ax.set_xticklabels([l for _, l, _ in PROBES], fontsize=9.5)
    ax.set_ylabel("similarity to a mouse's kinematics", fontsize=9.5)
    ax.set_title("coloured = matched to its OWN mouse's kinematics\n"
                 "grey = matched to another mouse's", fontsize=10.5)

    # (c) rank
    ax = axes[2]
    for si, (tag, lab, col) in enumerate(PROBES):
        p = out["probe"][tag]
        ax.bar(si, p["mean_rank"], color=col, width=.62, zorder=3)
        ax.text(si, p["mean_rank"] + .02, f"{p['mean_rank']:.2f}", ha="center",
                fontsize=9.5)
    ax.axhline(.5, color="#c0392b", lw=1.4, ls="--")
    ax.text(len(PROBES) - .5, .515, "chance", fontsize=9, color="#c0392b", ha="right")
    ax.set_xticks(range(len(PROBES)))
    ax.set_xticklabels([l for _, l, _ in PROBES], fontsize=9.5, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of other mice beaten", fontsize=9.5)
    ax.set_title("Can the test detect mouse identity at all?\n"
                 "the networks ARE driven by their own mouse's kinematics",
                 fontsize=10.5)

    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8.5)
    fig.suptitle("Does the mouse-swap control have any power?\n"
                 "if the networks cannot match their own mouse's kinematics, "
                 "the test cannot be passed by anything — including M1",
                 fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"similarity_power_check.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print("Saved similarity_power_check.png/.svg")


if __name__ == "__main__":
    main()
