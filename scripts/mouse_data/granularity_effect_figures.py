"""
granularity_effect_figures.py
=============================
report_metric_effect_sizes, once per sampling granularity.

Emits one two-panel figure per scheme (panel A = metric x architecture,
panel B = networks against the raw signals they map between), so the four can be
compared side by side or dropped into a deck individually.

Fixes two problems in seed_granularity_figure.py:

  1. SELECTION. rotation_metrics.N_BEST is 8, so analyse_data runs _select_best
     independently for M1 and for every network whenever a group holds more than
     8 reaches -- per-system rotationality selection, which is exactly what
     seed_correlation.py avoided. That silently contaminated the per-mouse and
     chunks10 columns. Every scheme here passes at most 8 reaches, identical for
     all systems, so no selection happens anywhere.

  2. COMPARABILITY. per-mouse now uses the same matched draws as
     seed_correlation.py (N_DRAW draws of 8 reaches, per-seed median), so that
     column should reproduce the published numbers rather than diverging.

Schemes, coarse to fine:

    per-mouse   8 matched reaches per mouse, N_DRAW draws     ~8 points
    chunks8     consecutive groups of 8 reaches              ~26 points
    chunks5     consecutive groups of 5 reaches              ~39 points
    chunks3     consecutive groups of 3 reaches              ~69 points

Individual reaches are impossible: jPCA needs >= 3 conditions.

UNCERTAINTY IS NOT THE SAME ON BOTH SIDES, and the figures say so. Networks have
20 seeds, so their interval is the spread over trained networks. The two raw
signals have no seed population -- for per-mouse their interval is over draws,
and for the chunk schemes there is only a single correlation, so the interval is
the Fisher-z interval of that correlation given the number of points.

Outputs:
    granularity_effects.json
    figures_mouse_ephys/report_effect_sizes_{scheme}.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python granularity_effect_figures.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, t as tdist

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
SIGNALS = [("feedback", "feedback (input)", "#6f7883"),
           ("muscle", "muscle (output)", "#aab1b9")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
SCHEMES = ["per-mouse", "chunks8", "chunks5", "chunks3"]
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
GREY = "#9aa2ab"
ALPHA = 0.05
OUT = HERE / "granularity_effects.json"
CACHE = HERE / "granularity_effects_points.pkl"


def fisher_ci(r, n):
    """95% CI half-width on r via Fisher z (returns lo, hi)."""
    if n < 4 or not np.isfinite(r) or abs(r) >= 1:
        return float("nan"), float("nan")
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def metrics_for(group_traj):
    r = analyse_data({i: t for i, t in enumerate(group_traj)}, TIMES)
    if r is None:
        return None
    return {mk: float(r[mk]) for mk, _ in METRICS}


def collect(al, sd, sig, pool, keys):
    """Per-scheme correlations. Returns {scheme: {system: [r, ...]}}."""
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    systems = ["m1"] + [s for s, _, _ in SIGNALS] + keys
    store = {}

    # ---- per-mouse: matched draws, exactly as seed_correlation.py ----------
    rng = np.random.default_rng(DRAW_SEED)
    acc = {f"{mk}|{k}": [] for mk, _ in METRICS for k in systems if k != "m1"}
    mice = sorted(pool, key=int)
    for d in range(N_DRAW):
        vals = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            rec, ok = {}, True
            for s in systems:
                src = (al[m] if s == "m1" else
                       sig[m] if s in ("feedback", "muscle") else sd[m])
                sub = "m1_new" if s == "m1" else s
                mv = metrics_for([src[x][sub] for x in take])
                if mv is None:
                    ok = False
                    break
                rec[s] = mv
            if ok:
                vals[m] = rec
        ms = list(vals)
        if len(ms) < 3:
            continue
        for mk, _ in METRICS:
            y = np.array([vals[m]["m1"][mk] for m in ms])
            for k in systems:
                if k == "m1":
                    continue
                x = np.array([vals[m][k][mk] for m in ms])
                good = np.isfinite(x) & np.isfinite(y)
                if good.sum() >= 3:
                    acc[f"{mk}|{k}"].append(float(pearsonr(x[good], y[good])[0]))
        print(f"  per-mouse draw {d + 1}/{N_DRAW}")
    store["per-mouse"] = {"acc": acc, "n_points": len(mice), "kind": "draws"}

    # ---- chunk schemes: deterministic groups, no selection -----------------
    for scheme in SCHEMES:
        if scheme == "per-mouse":
            continue
        k = int(scheme.replace("chunks", ""))
        rows = []
        for m, gids in pool.items():
            for i in range(len(gids) // k):
                grp = gids[i * k:(i + 1) * k]
                rec, ok = {}, True
                for s in systems:
                    src = (al[m] if s == "m1" else
                           sig[m] if s in ("feedback", "muscle") else sd[m])
                    sub = "m1_new" if s == "m1" else s
                    mv = metrics_for([src[x][sub] for x in grp])
                    if mv is None:
                        ok = False
                        break
                    rec[s] = mv
                if ok:
                    rows.append(rec)
        acc = {}
        for mk, _ in METRICS:
            y = np.array([r["m1"][mk] for r in rows], float)
            for kk in systems:
                if kk == "m1":
                    continue
                x = np.array([r[kk][mk] for r in rows], float)
                good = np.isfinite(x) & np.isfinite(y)
                acc[f"{mk}|{kk}"] = ([float(pearsonr(x[good], y[good])[0])]
                                     if good.sum() >= 3 else [])
        store[scheme] = {"acc": acc, "n_points": len(rows), "kind": "chunks"}
        print(f"  {scheme}: {len(rows)} points")

    pickle.dump(store, CACHE.open("wb"))
    return store


def summarise(store):
    """{scheme: {metric|label: {mean, lo, hi, p, source}}}"""
    out = {}
    for scheme in SCHEMES:
        s = store[scheme]
        acc, n_pts, kind = s["acc"], s["n_points"], s["kind"]
        res = {}
        for mk, mlab in METRICS:
            # networks: distribution over the 20 seeds
            for tag, lab, _ in ARCH:
                per_seed = []
                for sd_ in SEEDS:
                    v = acc.get(f"{mk}|{tag}|{sd_}", [])
                    if v:
                        per_seed.append(np.median(v))
                v = np.array(per_seed, float)
                v = v[np.isfinite(v)]
                if v.size < 3:
                    continue
                m, sdv = v.mean(), v.std(ddof=1)
                h = tdist.ppf(0.975, v.size - 1) * sdv / np.sqrt(v.size)
                from scipy.stats import ttest_1samp
                p = float(ttest_1samp(v, 0.0)[1])
                res[f"{mlab}|{lab}"] = {"mean": float(m), "lo": float(m - h),
                                        "hi": float(m + h), "p": p,
                                        "n": int(v.size), "source": "seeds",
                                        "kind": "network"}
            # signals: draws if available, else the single correlation's own CI
            for skey, slab, _ in SIGNALS:
                v = np.array(acc.get(f"{mk}|{skey}", []), float)
                v = v[np.isfinite(v)]
                if v.size == 0:
                    continue
                if kind == "draws" and v.size >= 3:
                    from scipy.stats import ttest_1samp
                    m, sdv = v.mean(), v.std(ddof=1)
                    h = tdist.ppf(0.975, v.size - 1) * sdv / np.sqrt(v.size)
                    lo, hi = m - h, m + h
                    p = float(ttest_1samp(v, 0.0)[1])
                    src = "draws"
                else:
                    m = float(v[0])
                    lo, hi = fisher_ci(m, n_pts)
                    p = float(pearsonr(np.zeros(2), np.zeros(2))[1]) if False else \
                        float(2 * (1 - tdist.cdf(
                            abs(m) * np.sqrt(max(n_pts - 2, 1)) /
                            np.sqrt(max(1 - m ** 2, 1e-12)), max(n_pts - 2, 1))))
                    src = "points"
                res[f"{mlab}|{slab}"] = {"mean": float(m), "lo": float(lo),
                                         "hi": float(hi), "p": p,
                                         "n": int(n_pts), "source": src,
                                         "kind": "signal"}
        out[scheme] = {"res": res, "n_points": n_pts}
    return out


def make_figure(scheme, res, n_points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(14.2, 5.4),
                            gridspec_kw={"width_ratios": [1.15, 1.0]})
    ROW, GAP = 1.0, 1.0

    def draw_panel(ax, rows_for_metric, title):
        lo = hi = 0.0
        ticks, labels, seps, y = [], [], [], 0.0
        for mk, mlab in METRICS:
            entries = rows_for_metric(mlab)
            if not entries:
                continue
            ys = []
            for lab, col, marker in entries:
                rec = res.get(f"{mlab}|{lab}")
                if rec is None:
                    ys.append(y); y += ROW; continue
                m, a, b = rec["mean"], rec["lo"], rec["hi"]
                sig = rec["p"] < ALPHA
                c = col if sig else GREY
                if np.isfinite(a) and np.isfinite(b):
                    lo, hi = min(lo, a), max(hi, b)
                    ax.plot([a, b], [y, y], "-", color=c, lw=2.0, alpha=.85,
                            zorder=3, solid_capstyle="butt")
                    for e in (a, b):
                        ax.plot([e, e], [y - .17, y + .17], "-", color=c, lw=1.4)
                ax.scatter([m], [y], s=58, zorder=5, marker=marker,
                           facecolor=c if sig else "white",
                           edgecolor=c, linewidth=1.6)
                offx = (b if np.isfinite(b) else m) if m >= 0 else \
                       (a if np.isfinite(a) else m)
                ax.annotate(f"{m:+.2f}", (offx + (0.02 if m >= 0 else -0.02), y),
                            ha="left" if m >= 0 else "right", va="center",
                            fontsize=8.4, color=c,
                            fontweight="bold" if sig else "normal")
                ys.append(y); y += ROW
            ticks.append(float(np.mean(ys))); labels.append(mlab)
            seps.append(y + GAP / 2 - ROW / 2); y += GAP
        if seps:
            seps.pop()
        for s in seps:
            ax.axhline(s, color="#dfe3e8", lw=1.0, zorder=0)
        ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.invert_yaxis()
        ax.grid(alpha=.22, axis="x")
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=11.5, loc="left", pad=10)
        ax.set_xlabel("mean r vs M1   (95% CI)", fontsize=10)
        return lo, hi

    l1, h1 = draw_panel(
        axs[0], lambda _: [(lab, col, "o") for _, lab, col in ARCH],
        "A   Every metric x architecture")
    l2, h2 = draw_panel(
        axs[1],
        lambda _: [(lab, col, "s") for _, lab, col in SIGNALS]
                  + [(lab, col, "o") for _, lab, col in ARCH],
        "B   Networks vs the signals they map between")
    lo, hi = min(l1, l2), max(h1, h2)
    for ax in axs:
        ax.set_xlim(lo - 0.14, hi + 0.16)

    handles = [Line2D([], [], marker="o", ls="none", ms=8, color=col,
                      markeredgecolor=col, label=lab) for _, lab, col in ARCH]
    handles += [Line2D([], [], marker="s", ls="none", ms=8, color=col,
                       markeredgecolor=col, label=lab) for _, lab, col in SIGNALS]
    handles += [Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="white",
                       color=GREY, markeredgecolor=GREY, label="not significant")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=3, frameon=False, fontsize=9.5)
    note = ("intervals: networks = spread over 20 trained networks;  "
            "signals = " + ("spread over 25 draws" if scheme == "per-mouse"
                            else f"Fisher-z on one correlation over {n_points} points"))
    fig.text(0.5, -0.155, note + "   |   8 mice, v2 keep reaches",
             ha="center", fontsize=9, color="#5a646e")
    fig.suptitle(f"How much does each rotation metric correlate with M1?"
                 f"     sampling: {scheme}  ({n_points} points)",
                 fontsize=13.5, y=1.02)
    for ext in ("png", "svg"):
        p = OUTD / f"report_effect_sizes_{scheme}.{ext}"
        fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {p.name}")
    import matplotlib.pyplot as plt2
    plt2.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and CACHE.exists():
        CACHE.unlink()

    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    sig = pickle.load(open(HERE / "traj_signals.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m])
                if g in keep and g in sd.get(m, {}) and g in sig.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    keys = [f"{t}|{s}" for t, _, _ in ARCH for s in SEEDS]
    print(f"{len(pool)} mice, {len(keys)} networks + {len(SIGNALS)} signals")

    store = collect(al, sd, sig, pool, keys)
    summ = summarise(store)
    json.dump({k: v["res"] for k, v in summ.items()}, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}\n")

    for scheme in SCHEMES:
        print(f"{'='*80}\n{scheme}  ({summ[scheme]['n_points']} points)\n{'='*80}")
        print(f"  {'metric':13s}{'system':18s}{'r':>8}{'95% CI':>19}{'p':>9}")
        for mk, mlab in METRICS:
            for lab in ([l for _, l, _ in ARCH] + [l for _, l, _ in SIGNALS]):
                rec = summ[scheme]["res"].get(f"{mlab}|{lab}")
                if rec is None:
                    continue
                star = " *" if rec["p"] < ALPHA else ""
                print(f"  {mlab:13s}{lab:18s}{rec['mean']:+8.3f}"
                      f"   [{rec['lo']:+.2f}, {rec['hi']:+.2f}]"
                      f"{rec['p']:9.4f}{star}")
        print()
        make_figure(scheme, summ[scheme]["res"], summ[scheme]["n_points"])


if __name__ == "__main__":
    main()
