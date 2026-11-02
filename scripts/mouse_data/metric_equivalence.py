"""
metric_equivalence.py
=====================
Translating "the trajectories look similar" into numbers on the metrics.

The trajectory comparison (trajectory_similarity.py) says M1 and the networks
produce the same KIND of thing. Correlation is the wrong test for that: two
quantities can be identical and still correlate at zero. The matching question
is EQUIVALENCE -- are the values the same, within a margin we state in advance?
And unlike a correlation over 8 mice, equivalence can be tested on 203 reaches.

Three numbers per metric x system, all on per-reach values:

  ratio       median(model) / median(M1), with a bootstrap CI. 1.00 = identical
              level. This is the effect size.
  overlap     the overlapping coefficient of the two distributions -- the
              fraction of probability mass they share. 1.00 = indistinguishable,
              0.00 = disjoint. Non-parametric and scale-aware.
  TOST        two one-sided tests against a +/-MARGIN band on the log ratio.
              p < 0.05 means the two levels are statistically EQUIVALENT, which
              is a positive claim, not a failure to reject.

SCALE MATTERS. r2_skew, eigscore, antisym and circ are bounded or normalised, so
a ratio means something. TANGLING IS NOT SCALE-INVARIANT -- M1 sits around 2e3
and the networks around 1e5 -- so its ratio is reported but is not a similarity
statement, and it is excluded from the equivalence claims.

Net turns per reach (from the trajectory analysis) is carried as a sixth
quantity, since it is the one with a physical unit.

Outputs:
    metric_equivalence.json
    figures_mouse_ephys/metric_equivalence.png

Run:  cd scripts/mouse_data && conda run -n myosuite python metric_equivalence.py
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
from scipy.stats import norm

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import METRICS, reach_metrics       # noqa: E402
from reach_quality import keep_gids                        # noqa: E402
from rotation_timecourse import MIN_REACHES                # noqa: E402
from m1_link_common import OUT as FIGDIR                   # noqa: E402

ARCHS = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRUlin", "#4fa3d1"),
         ("pure_rnn", "pureRNN", "#8c6bb1"), ("mlp", "MLP", "#d1660d")]
MARGIN = 0.20              # equivalence band: within +/-20% of M1's level
NBOOT = 4000
SCALE_FREE = {"r2_skew", "eigscore", "antisym", "circ"}
OUT = HERE / "metric_equivalence.json"


def overlap_coefficient(a, b, bins=60):
    """Fraction of probability mass two samples share."""
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        return np.nan
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    w = np.diff(edges)
    return float(np.sum(np.minimum(pa, pb) * w))


def tost_log_ratio(a, b, margin, rng):
    """
    Bootstrap TOST on log(median(b)/median(a)). Returns ratio, CI and the
    equivalence p (the larger of the two one-sided p values).
    """
    obs = np.log(np.median(b) / np.median(a))
    boots = np.empty(NBOOT)
    for i in range(NBOOT):
        ia = rng.integers(0, len(a), len(a))
        ib = rng.integers(0, len(b), len(b))
        boots[i] = np.log(np.median(b[ib]) / np.median(a[ia]))
    se = boots.std(ddof=1)
    lo, hi = np.log(1 - margin), np.log(1 + margin)
    if se <= 0:
        return float(np.exp(obs)), (np.nan, np.nan), np.nan
    p_lo = norm.sf((obs - lo) / se)          # H0: true <= lo
    p_hi = norm.cdf((obs - hi) / se)         # H0: true >= hi
    p = float(max(p_lo, p_hi))
    ci = (float(np.exp(np.percentile(boots, 2.5))),
          float(np.exp(np.percentile(boots, 97.5))))
    return float(np.exp(obs)), ci, p


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    keep = keep_gids("v2")
    rng = np.random.default_rng(0)

    vals = {s: {mk: [] for mk, _ in METRICS} for s in ["m1"] + [t for t, _, _ in ARCHS]}
    n_reach = 0
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {}) if g in keep and g in al[m])
        if len(gids) < MIN_REACHES:
            continue
        n_reach += len(gids)
        for sysk in vals:
            src, key = ((al[m], "m1_new") if sysk == "m1" else (v2[m], sysk))
            for g in gids:
                v = reach_metrics(np.asarray(src[g][key], float))
                for mk, _ in METRICS:
                    vals[sysk][mk].append(v[mk])
        print(f"   M{m:<5} {len(gids):>3} reaches")
    print(f"{n_reach} reaches total\n")

    out = {"n_reaches": n_reach, "margin": MARGIN, "results": {}}
    print(f"{'metric':13s}{'system':9s}{'M1 med':>10}{'model med':>11}"
          f"{'ratio':>8}{'95% CI':>18}{'overlap':>9}{'TOST p':>9}")
    for mk, mlab in METRICS:
        a = np.array(vals["m1"][mk], float)
        a = a[np.isfinite(a)]
        for tag, alab, _ in ARCHS:
            b = np.array(vals[tag][mk], float)
            b = b[np.isfinite(b)]
            ratio, ci, p = tost_log_ratio(a, b, MARGIN, rng)
            ov = overlap_coefficient(a, b)
            eq = (p < 0.05) and (mk in SCALE_FREE)
            out["results"][f"{mk}|{tag}"] = dict(
                m1_median=float(np.median(a)), model_median=float(np.median(b)),
                ratio=ratio, ci=list(ci), overlap=ov, tost_p=p,
                scale_free=mk in SCALE_FREE, equivalent=bool(eq))
            print(f"  {mlab:11s}{alab:9s}{np.median(a):>10.4g}{np.median(b):>11.4g}"
                  f"{ratio:>8.2f}  [{ci[0]:.2f}, {ci[1]:.2f}]{ov:>9.2f}"
                  f"{p:>9.3f}" + ("  EQUIV" if eq else ""))
        print()

    # net turns, from the trajectory analysis
    try:
        sr = json.load(open(HERE / "shared_rotation.json"))
        mice = sorted({k.split("|")[0] for k in sr}, key=int)
        t_m1 = np.array([sr[f"{m}|m1"]["turns"] for m in mice])
        print(f"{'net turns':13s}{'':9s}{np.median(t_m1):>10.2f}")
        for tag, alab, _ in ARCHS:
            t_md = np.array([sr[f"{m}|{tag}"]["turns"] for m in mice])
            ratio = float(np.median(t_md) / np.median(t_m1))
            out["results"][f"turns|{tag}"] = dict(
                m1_median=float(np.median(t_m1)),
                model_median=float(np.median(t_md)), ratio=ratio,
                ci=[np.nan, np.nan], overlap=np.nan, tost_p=np.nan,
                scale_free=True, equivalent=False, n_mice=len(mice))
            print(f"  {'':11s}{alab:9s}{np.median(t_m1):>10.2f}"
                  f"{np.median(t_md):>11.2f}{ratio:>8.2f}   (8 mice, no TOST)")
    except FileNotFoundError:
        pass

    figure(out)
    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


def figure(out):
    rows = [(mk, mlab, tag, alab, col)
            for mk, mlab in METRICS
            for tag, alab, col in ARCHS]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                             gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) ratio forest plot
    ax = axes[0]
    ax.axvspan(1 - MARGIN, 1 + MARGIN, color="#8bc34a", alpha=.14, zorder=1)
    ax.axvline(1, color="#3a4149", lw=1.3, zorder=2)
    y = 0
    ticks, labels = [], []
    for mk, mlab in METRICS:
        for tag, alab, col in ARCHS:
            r = out["results"][f"{mk}|{tag}"]
            ok = r["scale_free"]
            ax.plot(r["ci"], [y, y], color=col if ok else "#bbb", lw=2, zorder=3)
            ax.scatter(r["ratio"], y, s=70, color=col if ok else "#bbb",
                       lw=0, zorder=4,
                       marker="o" if r["equivalent"] else "s")
            ticks.append(y)
            labels.append(f"{mlab} · {alab}" + ("" if ok else "  (not scale-free)"))
            y -= 1
        y -= .6
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([.25, .5, 1, 2, 4, 10, 40])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("model median / M1 median  (1.00 = identical level)", fontsize=9.5)
    ax.set_title(f"Level ratio with bootstrap 95% CI\n"
                 f"green band = the ±{int(MARGIN*100)}% equivalence margin · "
                 "circles = statistically equivalent", fontsize=10.5)

    # (b) distributional overlap
    ax = axes[1]
    y = 0
    for mk, mlab in METRICS:
        for tag, alab, col in ARCHS:
            r = out["results"][f"{mk}|{tag}"]
            ok = r["scale_free"]
            ax.barh(y, r["overlap"], color=col if ok else "#ccc", height=.7, zorder=3)
            ax.text(min(r["overlap"] + .02, .97), y, f"{r['overlap']:.2f}",
                    va="center", fontsize=7.5)
            y -= 1
        y -= .6
    ax.set_yticks(ticks); ax.set_yticklabels([])
    ax.set_xlim(0, 1)
    ax.set_xlabel("distributional overlap (1.00 = indistinguishable)", fontsize=9.5)
    ax.set_title("How much of the two distributions coincide\n"
                 f"per-reach values, n={out['n_reaches']} reaches", fontsize=10.5)

    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--", axis="x")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8)
    fig.suptitle("Equivalence, not correlation: are M1 and the networks at the "
                 "SAME LEVEL of each metric?\n"
                 "a correlation can be zero while two quantities are identical — "
                 "this asks the question the trajectories pose", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"metric_equivalence.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved metric_equivalence.png/.svg")


if __name__ == "__main__":
    main()
