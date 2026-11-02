"""
seed_granularity_figure.py
==========================
The effect-size figure, repeated at four sampling granularities.

Circulation's original +0.89 died when the same 8 mice were re-aggregated into
finer groups -- +0.96 at n=4, +0.89 at n=7, +0.93 at n=8, +0.50 at n=18,
-0.04 at n=39. That collapse is the reason it is not reportable. The obvious
question is whether R2_skew and Tangling, which survived the 20-seed test at the
per-mouse level, survive the same re-aggregation.

Four schemes, coarse to fine, all on the v2 keep reaches:

    per-mouse   one point per mouse                     ~8 points
    chunks10    consecutive groups of 10 reaches       ~18 points
    chunks5     consecutive groups of 5 reaches        ~39 points
    chunks3     consecutive groups of 3 reaches        ~65 points

Individual reaches are NOT available: jPCA needs at least 3 conditions to fit,
so 3 is the floor.

For every scheme the correlation is computed across points between M1's metric
and each network's metric, then summarised across the 20 seeds per architecture
with a one-sample test -- the same sampling unit as seed_correlation.py, so the
per-mouse column should reproduce those numbers closely.

CAVEAT worth stating with the figure: at the per-mouse level analyse_data picks
the best-8 reaches internally, while the chunk schemes pass K <= 10 reaches and
so involve little or no selection. That difference is inherited from the
existing pipeline (it is how the all8 vs chunks numbers Mazen has already seen
were produced) and is kept for comparability, but it means the per-mouse column
is not a like-for-like of the others.

Outputs:
    seed_granularity.json
    figures_mouse_ephys/report_metric_effect_sizes_granularity.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python seed_granularity_figure.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
SCHEMES = ["per-mouse", "chunks10", "chunks5", "chunks3"]
GREY = "#9aa2ab"
ALPHA = 0.05
OUT = HERE / "seed_granularity.json"
CACHE = HERE / "seed_granularity_points.pkl"


def scheme_groups(pool, scheme):
    """[(mouse, [gids]), ...] for one granularity."""
    out = []
    for m, gids in pool.items():
        if scheme == "per-mouse":
            out.append((m, list(gids)))
        else:
            k = int(scheme.replace("chunks", ""))
            for i in range(len(gids) // k):
                out.append((m, list(gids[i * k:(i + 1) * k])))
    return out


def compute_points(al, sd, pool, keys):
    """metrics for M1 and every network, for every group of every scheme."""
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    store = {}
    for scheme in SCHEMES:
        groups = scheme_groups(pool, scheme)
        rows = []
        for m, gids in groups:
            r = analyse_data({i: al[m][g]["m1_new"] for i, g in enumerate(gids)},
                             TIMES)
            if r is None:
                continue
            rec = {"m1": {mk: float(r[mk]) for mk, _ in METRICS}}
            ok = True
            for k in keys:
                rr = analyse_data({i: sd[m][g][k] for i, g in enumerate(gids)},
                                  TIMES)
                if rr is None:
                    ok = False
                    break
                rec[k] = {mk: float(rr[mk]) for mk, _ in METRICS}
            if ok:
                rows.append({"mouse": m, "n": len(gids), "vals": rec})
        store[scheme] = rows
        print(f"  {scheme:11s} {len(rows):>4} points")
    pickle.dump(store, CACHE.open("wb"))
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and CACHE.exists():
        CACHE.unlink()

    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in sd.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    keys = [f"{t}|{s}" for t, _, _ in ARCH for s in SEEDS]
    print(f"{len(pool)} mice, {len(keys)} seed models")
    store = compute_points(al, sd, pool, keys)

    results = {}
    print(f"\n{'='*92}")
    print("one-sample test on per-seed correlations (n = 20 networks per cell)")
    print(f"{'='*92}")
    for scheme in SCHEMES:
        rows = store[scheme]
        print(f"\n  {scheme}  ({len(rows)} points)")
        print(f"    {'metric':13s}{'architecture':16s}{'mean r':>9}{'sd':>7}"
              f"{'p':>9}{'+ve':>8}")
        for mk, mlab in METRICS:
            y = np.array([r["vals"]["m1"][mk] for r in rows], float)
            for tag, lab, _ in ARCH:
                per_seed = []
                for s in SEEDS:
                    x = np.array([r["vals"][f"{tag}|{s}"][mk] for r in rows], float)
                    good = np.isfinite(x) & np.isfinite(y)
                    if good.sum() >= 3:
                        per_seed.append(pearsonr(x[good], y[good])[0])
                v = np.array(per_seed, float)
                v = v[np.isfinite(v)]
                if v.size < 3:
                    continue
                t, p = ttest_1samp(v, 0.0)
                results[f"{scheme}|{mlab}|{lab}"] = {
                    "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                    "p": float(p), "n_seeds": int(v.size),
                    "n_points": len(rows), "n_pos": int((v > 0).sum())}
                star = " *" if p < ALPHA else ""
                print(f"    {mlab:13s}{lab:16s}{v.mean():+9.3f}"
                      f"{v.std(ddof=1):7.3f}{p:9.4f}"
                      f"{int((v > 0).sum()):4d}/{v.size}{star}")

    json.dump(results, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")
    make_figure(results, store)


def make_figure(results, store):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import t as tdist

    OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, len(SCHEMES), figsize=(19.0, 5.6), squeeze=False)
    ROW, GAP = 1.0, 1.0
    lo = hi = 0.0

    for j, scheme in enumerate(SCHEMES):
        ax = axs[0][j]
        ticks, labels, seps, y = [], [], [], 0.0
        for mk, mlab in METRICS:
            ys = []
            for tag, lab, col in ARCH:
                rec = results.get(f"{scheme}|{mlab}|{lab}")
                if rec is None:
                    ys.append(y); y += ROW; continue
                m = rec["mean"]
                h = tdist.ppf(0.975, rec["n_seeds"] - 1) * rec["sd"] / np.sqrt(rec["n_seeds"])
                sig = rec["p"] < ALPHA
                c = col if sig else GREY
                lo, hi = min(lo, m - h), max(hi, m + h)
                ax.plot([m - h, m + h], [y, y], "-", color=c, lw=2.0,
                        alpha=.85, zorder=3, solid_capstyle="butt")
                for e in (m - h, m + h):
                    ax.plot([e, e], [y - .17, y + .17], "-", color=c, lw=1.4)
                ax.scatter([m], [y], s=54, zorder=5,
                           facecolor=c if sig else "white",
                           edgecolor=c, linewidth=1.6)
                off = h + 0.02
                ax.annotate(f"{m:+.2f}", (m + (off if m >= 0 else -off), y),
                            ha="left" if m >= 0 else "right", va="center",
                            fontsize=8.0, color=c,
                            fontweight="bold" if sig else "normal")
                ys.append(y); y += ROW
            ticks.append(float(np.mean(ys))); labels.append(mlab)
            seps.append(y + GAP / 2 - ROW / 2); y += GAP
        seps.pop()
        for s in seps:
            ax.axhline(s, color="#dfe3e8", lw=1.0, zorder=0)
        ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels if j == 0 else [""] * len(ticks),
                           fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.invert_yaxis()
        ax.grid(alpha=.22, axis="x")
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"{scheme}\n{len(store[scheme])} points",
                     fontsize=11, loc="left")
        ax.set_xlabel("mean r vs M1 across 20 networks", fontsize=9.5)

    for ax in axs[0]:
        ax.set_xlim(lo - 0.12, hi + 0.14)

    handles = [Line2D([], [], marker="o", ls="none", ms=8, color=col,
                      markeredgecolor=col, label=lab) for _, lab, col in ARCH]
    handles += [Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="white",
                       color=GREY, markeredgecolor=GREY, label="not significant")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=4, frameon=False, fontsize=10)
    fig.text(0.5, -0.15,
             "coarse to fine; each point is a group of reaches. per-mouse uses "
             "analyse_data's internal best-8 selection, the chunk schemes do not "
             "- so the first column is not a like-for-like of the others.",
             ha="center", fontsize=9, color="#5a646e")
    fig.suptitle("Do the 20-seed correlations survive finer sampling?",
                 fontsize=14, y=1.03)
    for ext in ("png", "svg"):
        p = OUTD / f"report_metric_effect_sizes_granularity.{ext}"
        fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {p.name}")


if __name__ == "__main__":
    main()
