"""
delay50_tangling.py
===================
Focused summary of tangling for the delay-50 ms (fb50only) networks.

Sources (no recomputation):
  metrics_vs_untrained.json - 20 seeds, original training (all 409 reaches)
  cv_v2_analysis.json       - 5 seeds, v2-only training, held-out reaches

Prints per architecture: trained vs untrained (ratio, seeds improved, p),
fold from M1, position relative to the kinematics input, per-mouse values,
across-mouse / per-reach correlation with M1.
Figure: figures_mouse_ephys/delay50_tangling.{png,svg}

Run: cd scripts/mouse_data && conda run -n myosuite python delay50_tangling.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
ARCH = {"rnn": "GRU+MLP", "gru_linear": "GRU+linear", "pure_rnn": "vanilla RNN", "mlp": "MLP"}
UNTR = {"gru_linear": "rnn"}
gm = lambda x: float(np.exp(np.mean(np.log(x))))          # noqa: E731


def main():
    o = json.load(open(HERE / "metrics_vs_untrained.json"))
    cv = json.load(open(HERE / "cv_v2_analysis.json"))
    mice = cv["mice"]
    m1 = np.array([cv["M1_level"][m]["tangling"] for m in mice])
    kin = np.array([cv["kin_level"][m]["tangling"] for m in mice])
    mus = np.array([cv["mus_level"][m]["tangling"] for m in mice])
    print(f"M1 per mouse   {np.round(m1, 3)}  median {np.median(m1):.3f}")
    print(f"kinematics     {np.round(kin, 3)}  median {np.median(kin):.3f}")
    print(f"muscles        {np.round(mus, 3)}  median {np.median(mus):.3f}\n")

    print("A) ORIGINAL 20 seeds (Wilcoxon paired by seed, Holm over 90 tests)")
    orig = {t["arch"]: t for t in o["tests"] if t["cond"] == "fb50only" and t["metric"] == "tangling"}
    for a, t in orig.items():
        print(f"   {ARCH[a]:12s} untrained {t['median_untrained']:.3f} -> trained {t['median_trained']:.3f}"
              f"  x{t['ratio']:.2f}  lower in {t['n_down']}/20  p_holm {t['p_holm']:.1e}  verdict {t['verdict']}"
              f"  | x{t['median_trained'] / np.median(m1):.2f} of M1")

    print("\nB) HELD-OUT v2 (5 seeds x 5 folds; per-seed value = median over mice)")
    n = cv["nets"]
    rows = {}
    for a in ARCH:
        tr = np.array([[s["level"]["tangling"][i] for i in range(len(mice))] for s in n[f"fb50only|trained|{a}"]])
        un = np.array([[s["level"]["tangling"][i] for i in range(len(mice))]
                       for s in n[f"fb50only|untrained|{UNTR.get(a, a)}"]])
        rows[a] = (tr, un)
        st, su = np.median(tr, 1), np.median(un, 1)
        fold = np.exp(np.median(np.abs(np.log(tr) - np.log(m1)), 1))
        c = cv["corr_tests"][f"fb50only|trained|{a}"]
        print(f"   {ARCH[a]:12s} untrained {np.median(su):.3f} -> trained {np.median(st):.3f}"
              f"  x{np.median(st) / np.median(su):.2f}  lower in {np.sum(st < su)}/5"
              f"  | x{np.median(st) / np.median(m1):.2f} of M1 (fold-dist {np.median(fold):.2f})"
              f"  | across-mouse r {c['mouse_r_tangling']['trained']:+.2f} (untr {c['mouse_r_tangling']['untrained']:+.2f})"
              f"  reach Z2 {c['reach_Z2']['trained']:+.2f} (untr {c['reach_Z2']['untrained']:+.2f})")
    print("\n   per mouse (held-out, mean over seeds):")
    print(f"   {'':22s}" + "".join(f"{'M' + m:>8s}" for m in mice))
    print(f"   {'M1':22s}" + "".join(f"{v:8.3f}" for v in m1))
    for a, (tr, un) in rows.items():
        print(f"   {ARCH[a] + ' trained':22s}" + "".join(f"{v:8.3f}" for v in tr.mean(0)))
        print(f"   {ARCH[a] + ' untrained':22s}" + "".join(f"{v:8.3f}" for v in un.mean(0)))
    print(f"   {'kinematics':22s}" + "".join(f"{v:8.3f}" for v in kin))
    figure(mice, m1, kin, mus, rows, orig)


def figure(mice, m1, kin, mus, rows, orig):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
    rng = np.random.default_rng(0)
    x = np.arange(len(ARCH))
    for i, a in enumerate(ARCH):
        t = orig[a]
        for j, (vals, col) in enumerate(((t["untrained"], "0.6"), (t["trained"], "C0"))):
            xx = i + (j - .5) * .35
            a1.scatter(xx + rng.uniform(-.06, .06, len(vals)), vals, s=12, color=col, alpha=.7)
            a1.hlines(np.median(vals), xx - .13, xx + .13, color="k", lw=2)
        s = "***" if t["p_holm"] < .001 else "**" if t["p_holm"] < .01 else "*" if t["p_holm"] < .05 else "n.s."
        a1.text(i, max(t["untrained"]) * 1.12, s, ha="center", fontsize=11)
    a1.axhspan(m1.min(), m1.max(), color="green", alpha=.15, label="M1 range")
    a1.axhline(np.median(kin), color="red", ls="--", label="kinematics input")
    a1.axhline(np.median(mus), color="goldenrod", ls=":", label="muscles")
    a1.set_yscale("log"); a1.set_xticks(x); a1.set_xticklabels(ARCH.values())
    a1.set_ylabel("tangling (median Q)")
    a1.set_title("Delay 50 ms, 20 seeds (original)\ngrey untrained, blue trained", fontsize=10)
    a1.legend(fontsize=7.5, loc="lower left")

    xm = np.arange(len(mice))
    a2.plot(xm, m1, "o-", color="green", lw=2.5, label="M1")
    a2.plot(xm, kin, "s--", color="red", label="kinematics")
    for k, (a, (tr, un)) in enumerate(rows.items()):
        a2.plot(xm, tr.mean(0), "o-", color=f"C{k}", label=f"{ARCH[a]} trained")
        a2.plot(xm, un.mean(0), "x:", color=f"C{k}", alpha=.6)
    a2.set_yscale("log"); a2.set_xticks(xm); a2.set_xticklabels([f"M{m}" for m in mice])
    a2.set_ylabel("tangling"); a2.set_title("Held-out v2, per mouse (x: untrained)", fontsize=10)
    a2.legend(fontsize=7.5, ncol=2)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"delay50_tangling.{ext}", dpi=150, bbox_inches="tight")
    print("\nsaved figures_mouse_ephys/delay50_tangling.png/.svg")


if __name__ == "__main__":
    main()
