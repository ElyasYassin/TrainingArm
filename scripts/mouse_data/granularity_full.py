"""
granularity_full.py
===================
Effect sizes AND the underlying scatters, for four sampling schemes.

Produces, per scheme, the two-panel effect-size figure (metric x architecture,
and networks against the raw signals) plus a scatter grid showing the actual
correlation behind every point in that figure -- so each summary number can be
checked against the cloud it came from.

Schemes, coarse to fine:

    extremes    4 mice: the 2 lowest and 2 highest on the M1 metric   4 points
    per-mouse   8 matched reaches per mouse, N_DRAW draws             8 points
    chunks8     consecutive groups of 8 reaches                      ~23 points
    chunks5     consecutive groups of 5 reaches                      ~39 points

READ `extremes` WITH CARE. It picks mice by their M1 value, i.e. by one of the
two variables being correlated, and discards the middle of the distribution.
That inflates |r| mechanically. It is included because it is in the existing
pipeline and appears in figures already circulated, not because it is evidence.

Individual reaches are impossible: jPCA needs >= 3 conditions to fit a plane, so
groups of 3 are the floor and even those were dropped here in favour of the
extremes view.

No per-system selection anywhere: rotation_metrics.N_BEST is 8, so every scheme
passes at most 8 reaches, identical for M1, the signals and every network.

Outputs:
    granularity_full.pkl / .json
    figures_mouse_ephys/report_effect_sizes_{scheme}.png / .svg
    figures_mouse_ephys/report_scatter_{scheme}.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python granularity_full.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp, t as tdist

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
SCHEMES = ["extremes", "per-mouse", "chunks8", "chunks5"]
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
GREY = "#9aa2ab"
ALPHA = 0.05
PKL = HERE / "granularity_full.pkl"
OUT = HERE / "granularity_full.json"


def label_of(key):
    for t, l, _ in ARCH:
        if key == t:
            return l
    for s, l, _ in SIGNALS:
        if key == s:
            return l
    return key


def metrics_for(traj_list):
    r = analyse_data({i: t for i, t in enumerate(traj_list)}, TIMES)
    if r is None:
        return None
    return {mk: float(r[mk]) for mk, _ in METRICS}


def collect(al, sd, sig, pool, keys):
    """Raw per-point metric values for every scheme."""
    if PKL.exists():
        return pickle.load(open(PKL, "rb"))
    systems = ["m1"] + [s for s, _, _ in SIGNALS] + keys
    mice = sorted(pool, key=int)

    def measure(m, gids):
        rec = {}
        for s in systems:
            src = (al[m] if s == "m1" else
                   sig[m] if s in ("feedback", "muscle") else sd[m])
            sub = "m1_new" if s == "m1" else s
            mv = metrics_for([src[x][sub] for x in gids])
            if mv is None:
                return None
            rec[s] = mv
        return rec

    store = {}

    # ---- per-mouse: matched draws (extremes is derived from these) ---------
    rng = np.random.default_rng(DRAW_SEED)
    draws = []
    for d in range(N_DRAW):
        vals = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            rec = measure(m, take)
            if rec is not None:
                vals[m] = rec
        if len(vals) >= 3:
            draws.append(vals)
        print(f"  per-mouse draw {d + 1}/{N_DRAW}")
    store["per-mouse"] = {"draws": draws, "kind": "draws"}
    store["extremes"] = {"draws": draws, "kind": "draws"}   # subset at use time

    # ---- chunk schemes ----------------------------------------------------
    for scheme in ("chunks8", "chunks5"):
        k = int(scheme.replace("chunks", ""))
        rows = []
        for m in mice:
            gids = pool[m]
            for i in range(len(gids) // k):
                rec = measure(m, gids[i * k:(i + 1) * k])
                if rec is not None:
                    rows.append({"mouse": m, "vals": rec})
        store[scheme] = {"rows": rows, "kind": "chunks"}
        print(f"  {scheme}: {len(rows)} points")

    pickle.dump(store, PKL.open("wb"))
    return store


def points_for(store, scheme, mk):
    """[(x_by_system, y_m1)] as dict-of-arrays, for one metric."""
    s = store[scheme]
    if s["kind"] == "chunks":
        rows = s["rows"]
        y = np.array([r["vals"]["m1"][mk] for r in rows], float)
        xs = {k: np.array([r["vals"][k][mk] for r in rows], float)
              for k in rows[0]["vals"] if k != "m1"}
        return [(xs, y)]
    # draws: one (xs, y) per draw; extremes trims to the 4 extreme mice on M1
    out = []
    for vals in s["draws"]:
        ms = sorted(vals, key=lambda m: vals[m]["m1"][mk])
        if scheme == "extremes":
            if len(ms) < 4:
                continue
            ms = ms[:2] + ms[-2:]
        y = np.array([vals[m]["m1"][mk] for m in ms], float)
        xs = {k: np.array([vals[m][k][mk] for m in ms], float)
              for k in vals[ms[0]] if k != "m1"}
        out.append((xs, y))
    return out


def summarise(store):
    res = {}
    npts = {}
    for scheme in SCHEMES:
        res[scheme] = {}
        for mk, mlab in METRICS:
            blocks = points_for(store, scheme, mk)
            npts[scheme] = len(blocks[0][1])
            # per-system list of correlations (one per draw, or a single one)
            per_sys = {}
            for xs, y in blocks:
                for k, x in xs.items():
                    good = np.isfinite(x) & np.isfinite(y)
                    if good.sum() >= 3:
                        per_sys.setdefault(k, []).append(
                            float(pearsonr(x[good], y[good])[0]))
            # networks: median over draws per seed, then spread across seeds
            for tag, lab, _ in ARCH:
                per_seed = [np.median(per_sys[f"{tag}|{s}"])
                            for s in SEEDS if per_sys.get(f"{tag}|{s}")]
                v = np.array(per_seed, float)
                v = v[np.isfinite(v)]
                if v.size < 3:
                    continue
                m, sdv = v.mean(), v.std(ddof=1)
                h = tdist.ppf(0.975, v.size - 1) * sdv / np.sqrt(v.size)
                res[scheme][f"{mlab}|{lab}"] = {
                    "mean": float(m), "lo": float(m - h), "hi": float(m + h),
                    "p": float(ttest_1samp(v, 0.0)[1]), "n": int(v.size),
                    "kind": "network"}
            # signals
            for skey, slab, _ in SIGNALS:
                v = np.array(per_sys.get(skey, []), float)
                v = v[np.isfinite(v)]
                if v.size == 0:
                    continue
                if v.size >= 3:
                    m, sdv = v.mean(), v.std(ddof=1)
                    h = tdist.ppf(0.975, v.size - 1) * sdv / np.sqrt(v.size)
                    lo, hi, p = m - h, m + h, float(ttest_1samp(v, 0.0)[1])
                else:
                    m = float(v[0])
                    n = npts[scheme]
                    z, se = np.arctanh(np.clip(m, -.999, .999)), 1 / np.sqrt(max(n - 3, 1))
                    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
                    df = max(n - 2, 1)
                    tstat = abs(m) * np.sqrt(df) / np.sqrt(max(1 - m ** 2, 1e-12))
                    p = float(2 * (1 - tdist.cdf(tstat, df)))
                res[scheme][f"{mlab}|{slab}"] = {
                    "mean": float(m), "lo": float(lo), "hi": float(hi),
                    "p": float(p), "n": int(v.size), "kind": "signal"}
        res[scheme]["_n_points"] = npts[scheme]
    return res


# ───────────────────────────── figures ──────────────────────────────────────
def forest_figure(scheme, res, n_points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(14.2, 5.4),
                            gridspec_kw={"width_ratios": [1.15, 1.0]})
    ROW, GAP = 1.0, 1.0

    def panel(ax, entries_fn, title):
        lo = hi = 0.0
        ticks, labels, seps, y = [], [], [], 0.0
        for mk, mlab in METRICS:
            ys = []
            for lab, col, marker in entries_fn():
                rec = res.get(f"{mlab}|{lab}")
                if rec is None:
                    ys.append(y); y += ROW; continue
                m, a, b = rec["mean"], rec["lo"], rec["hi"]
                sg = rec["p"] < ALPHA
                c = col if sg else GREY
                if np.isfinite(a) and np.isfinite(b):
                    lo, hi = min(lo, a), max(hi, b)
                    ax.plot([a, b], [y, y], "-", color=c, lw=2.0, alpha=.85,
                            zorder=3, solid_capstyle="butt")
                    for e in (a, b):
                        ax.plot([e, e], [y - .17, y + .17], "-", color=c, lw=1.4)
                ax.scatter([m], [y], s=58, zorder=5, marker=marker,
                           facecolor=c if sg else "white", edgecolor=c, linewidth=1.6)
                tip = b if (m >= 0 and np.isfinite(b)) else (a if np.isfinite(a) else m)
                ax.annotate(f"{m:+.2f}", (tip + (0.02 if m >= 0 else -0.02), y),
                            ha="left" if m >= 0 else "right", va="center",
                            fontsize=8.4, color=c,
                            fontweight="bold" if sg else "normal")
                ys.append(y); y += ROW
            ticks.append(float(np.mean(ys))); labels.append(mlab)
            seps.append(y + GAP / 2 - ROW / 2); y += GAP
        seps.pop()
        for s in seps:
            ax.axhline(s, color="#dfe3e8", lw=1.0, zorder=0)
        ax.axvline(0, color="#3a4149", lw=1.2, zorder=2)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.invert_yaxis(); ax.grid(alpha=.22, axis="x"); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=11.5, loc="left", pad=10)
        ax.set_xlabel("mean r vs M1   (95% CI)", fontsize=10)
        return lo, hi

    l1, h1 = panel(axs[0], lambda: [(l, c, "o") for _, l, c in ARCH],
                   "A   Every metric x architecture")
    l2, h2 = panel(axs[1],
                   lambda: [(l, c, "s") for _, l, c in SIGNALS]
                           + [(l, c, "o") for _, l, c in ARCH],
                   "B   Networks vs the signals they map between")
    for ax in axs:
        ax.set_xlim(min(l1, l2) - 0.14, max(h1, h2) + 0.16)

    h = [Line2D([], [], marker="o", ls="none", ms=8, color=c, markeredgecolor=c,
                label=l) for _, l, c in ARCH]
    h += [Line2D([], [], marker="s", ls="none", ms=8, color=c, markeredgecolor=c,
                 label=l) for _, l, c in SIGNALS]
    h += [Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="white",
                 color=GREY, markeredgecolor=GREY, label="not significant")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=3, frameon=False, fontsize=9.5)
    warn = ("  |  CAUTION: mice picked by their M1 value - |r| is inflated"
            if scheme == "extremes" else "")
    fig.text(0.5, -0.155,
             "networks: spread over 20 trained networks   |   8 mice, v2 keep"
             + warn, ha="center", fontsize=9, color="#5a646e")
    fig.suptitle("How much does each rotation metric correlate with M1?"
                 f"     sampling: {scheme}  ({n_points} points)",
                 fontsize=13.5, y=1.02)
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"report_effect_sizes_{scheme}.{ext}",
                    dpi=165 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report_effect_sizes_{scheme}")


def scatter_figure(scheme, store, res):
    """The cloud behind every point in the forest figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
    cols = [(l, c, k) for k, l, c in ARCH] + [(l, c, k) for k, l, c in SIGNALS]
    fig, axs = plt.subplots(len(METRICS), len(cols),
                            figsize=(3.3 * len(cols), 3.1 * len(METRICS)),
                            squeeze=False)
    for i, (mk, mlab) in enumerate(METRICS):
        blocks = points_for(store, scheme, mk)
        for j, (lab, col, key) in enumerate(cols):
            ax = axs[i][j]
            is_net = any(key == t for t, _, _ in ARCH)
            if is_net:
                # representative seed: the one whose r is nearest the median
                rs = {}
                for s in SEEDS:
                    vv = []
                    for xs, y in blocks:
                        x = xs.get(f"{key}|{s}")
                        if x is None:
                            continue
                        good = np.isfinite(x) & np.isfinite(y)
                        if good.sum() >= 3:
                            vv.append(pearsonr(x[good], y[good])[0])
                    if vv:
                        rs[s] = float(np.median(vv))
                if not rs:
                    ax.axis("off"); continue
                med = np.median(list(rs.values()))
                pick = min(rs, key=lambda s: abs(rs[s] - med))
                xkey = f"{key}|{pick}"
                sub = f"seed {pick} (median of 20)"
            else:
                xkey, sub = key, "single signal"
            xs_all, ys_all = [], []
            for xs, y in blocks:
                x = xs.get(xkey)
                if x is None:
                    continue
                good = np.isfinite(x) & np.isfinite(y)
                xs_all.append(x[good]); ys_all.append(y[good])
            if not xs_all:
                ax.axis("off"); continue
            X = np.concatenate(xs_all); Y = np.concatenate(ys_all)
            ax.scatter(X, Y, s=22, color=col, alpha=.45 if len(blocks) > 1 else .85,
                       edgecolor="white", linewidth=.4, zorder=3)
            if X.size >= 3 and np.ptp(X) > 0:
                r, p = pearsonr(X, Y)
                b1, b0 = np.polyfit(X, Y, 1)
                xr = np.linspace(X.min(), X.max(), 50)
                ax.plot(xr, b1 * xr + b0, "-", color=col, lw=1.8, zorder=4)
                ax.set_title(f"{lab}\nr={r:+.2f}  p={p:.3g}  n={X.size}",
                             fontsize=9, loc="left")
            ax.grid(alpha=.2); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{mlab}\nM1", fontsize=9.5)
            ax.set_xlabel(sub, fontsize=7.5, color="#6b737d")
    fig.suptitle(f"Correlation behind every point - sampling: {scheme}\n"
                 "x = system's metric, y = M1's metric; each dot is one "
                 + ("mouse (pooled over 25 draws)" if store[scheme]["kind"] == "draws"
                    else "chunk"),
                 fontsize=13, y=1.005)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"report_scatter_{scheme}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report_scatter_{scheme}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and PKL.exists():
        PKL.unlink()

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
    res = summarise(store)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}\n")

    for scheme in SCHEMES:
        n = res[scheme]["_n_points"]
        print(f"{'='*78}\n{scheme}  ({n} points)"
              + ("   [mice picked by M1 value - |r| inflated]"
                 if scheme == "extremes" else "") + f"\n{'='*78}")
        print(f"  {'metric':13s}{'system':18s}{'r':>8}{'95% CI':>19}{'p':>9}")
        for mk, mlab in METRICS:
            for lab in [l for _, l, _ in ARCH] + [l for _, l, _ in SIGNALS]:
                rec = res[scheme].get(f"{mlab}|{lab}")
                if rec is None:
                    continue
                print(f"  {mlab:13s}{lab:18s}{rec['mean']:+8.3f}"
                      f"   [{rec['lo']:+.2f}, {rec['hi']:+.2f}]{rec['p']:9.4f}"
                      + (" *" if rec["p"] < ALPHA else ""))
        print()
        forest_figure(scheme, res[scheme], n)
        scatter_figure(scheme, store, res[scheme])


if __name__ == "__main__":
    main()
