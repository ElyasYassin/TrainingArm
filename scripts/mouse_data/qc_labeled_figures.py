"""
qc_labeled_figures.py
=====================
Re-renders the reach-quality correlation figures with every scatter point
annotated with the mouse it came from, and emits both variants (all reaches /
good reaches only) side by side instead of only the 'keep' variant.

Reads the metric caches written by metric_correlation_report_qc.py
(qc_permouse.pkl, qc_chunks_K10.pkl, qc_chunks_K5.pkl) -- nothing is
recomputed, so this runs in seconds and cannot drift from the numbers in
report_summary_qc.json.

Outputs (figures_mouse_ephys/):
    report_qclab_<scheme>_<variant>.png/.svg   labelled correlation grids
    report_qclab_delta.png/.svg                all-vs-keep, per-metric labels
    report_qclab_shift.png/.svg                per-mouse metric shift, all->keep
    report_qc_labeled.json                     correlations + point coordinates
                                               with mouse ids, for the write-up

Pass `aligned` to run the same rendering against the model-window caches
(aligned_permouse.pkl, aligned_chunks_K*.pkl) instead, writing report_alab_*.
Those are the figures the current report uses, since M1 there is windowed to
the interval the models actually saw.

Run:  cd scripts/mouse_data && python qc_labeled_figures.py [aligned]
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

# which analysis to render: the true-reach caches, or the model-window ones
ALIGNED = len(sys.argv) > 1 and sys.argv[1].lower().startswith("align")
CACHE = "aligned" if ALIGNED else "qc"
TAG = "alab" if ALIGNED else "qclab"
JSON_OUT = f"report_{'aligned' if ALIGNED else 'qc'}_labeled.json"
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
C_MLP, C_RNN, C_GREEN = "#ff7f0e", "#1f77b4", "#2ca02c"

METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
PAIRS = [("mlp", "m1_new", "MLP", "M1", C_MLP),
         ("rnn", "m1_new", "RNN", "M1", C_RNN),
         ("rnn", "mlp", "RNN", "MLP", C_GREEN)]
SCHEMES = ("all8", "no_outlier", "extremes", "chunks10", "chunks5")
VARIANTS = ("all", "keep")
MICE = ["49", "56", "58", "59", "97", "159", "164", "271"]
MCOL = {m: plt.cm.tab10(i % 10) for i, m in enumerate(MICE)}


# ── point sets ───────────────────────────────────────────────────────────────
def scheme_points(scheme, rows, chunks, mkey):
    if scheme == "chunks10":
        return chunks[10]
    if scheme == "chunks5":
        return chunks[5]
    if scheme == "all8":
        return rows
    if scheme == "no_outlier":
        return [r for r in rows if r["mouse"] != "271"]
    if scheme == "extremes":
        vals = [(r, r["vals"][mkey]["m1_new"]) for r in rows
                if np.isfinite(r["vals"][mkey]["m1_new"])]
        vals.sort(key=lambda t: t[1])
        return [t[0] for t in vals[:2] + vals[-2:]]
    raise ValueError(scheme)


def corr(pts, mkey, xk, yk):
    x = np.array([p["vals"][mkey][xk] for p in pts], float)
    y = np.array([p["vals"][mkey][yk] for p in pts], float)
    ok = np.isfinite(x) & np.isfinite(y)
    mice = [p["mouse"] for p, o in zip(pts, ok) if o]
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None, x, y, mice
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    return dict(r=float(r), p=float(p), rho=float(rho), p_rho=float(ps),
                n=int(len(x))), x, y, mice


def label_points(ax, x, y, mice, per_mouse):
    """Text label on every point. Chunk schemes repeat a mouse, so the label
    doubles as the colour key and the duplicate count is visible."""
    seen = {}
    for xi, yi, m in zip(x, y, mice):
        seen[m] = seen.get(m, 0) + 1
        txt = f"M{m}" if per_mouse else str(m)
        ax.annotate(txt, (xi, yi), xytext=(3.5, 3.0), textcoords="offset points",
                    fontsize=6.0 if per_mouse else 5.0, color=MCOL.get(m, "0.3"),
                    fontweight="bold" if per_mouse else "normal",
                    zorder=4, clip_on=True)


def panel(ax, pts, mkey, xk, yk, xlab, ylab, color, per_mouse):
    res, x, y, mice = corr(pts, mkey, xk, yk)
    if res is None:
        ax.text(0.5, 0.5, "n<3", ha="center", va="center"); ax.set_axis_off()
        return None, []
    cols = [MCOL.get(m, "0.4") for m in mice]
    ax.scatter(x, y, c=cols, s=44 if per_mouse else 20,
               edgecolor="white", linewidth=0.6 if per_mouse else 0.3,
               alpha=0.95 if per_mouse else 0.85, zorder=3)
    label_points(ax, x, y, mice, per_mouse)
    sl, ic = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()])
    ax.plot(xs, sl * xs + ic, color=color if res["p"] < 0.05 else "0.6",
            lw=1.7 if res["p"] < 0.05 else 1.2,
            ls="-" if res["p"] < 0.05 else "--", zorder=2)
    ax.set_xlabel(xlab, fontsize=8); ax.set_ylabel(ylab, fontsize=8)
    ax.set_title(f"{xlab} v {ylab}: r={res['r']:+.2f} p={res['p']:.3f} | "
                 f"ρ={res['rho']:+.2f} n={res['n']}", fontsize=8,
                 color="black" if res["p"] < 0.05 else "0.35",
                 fontweight="bold" if res["p"] < 0.05 else "normal")
    ax.tick_params(labelsize=7)
    ax.margins(0.12)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    pointlist = [{"mouse": m, "x": float(xi), "y": float(yi)}
                 for xi, yi, m in zip(x, y, mice)]
    return res, pointlist


def make_figure(scheme, variant, rows, chunks, summary, points_out):
    per_mouse = not scheme.startswith("chunks")
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(12, 3.0 * len(METRICS)))
    n_mice = len({r["mouse"] for r in rows})
    for i, (mkey, mlab) in enumerate(METRICS):
        pts = scheme_points(scheme, rows, chunks, mkey)
        for j, (xk, yk, xlab, ylab, color) in enumerate(PAIRS):
            res, pl = panel(axes[i, j], pts, mkey, xk, yk, xlab, ylab, color, per_mouse)
            if res:
                summary.append(dict(variant=variant, scheme=scheme, metric=mlab,
                                    pair=f"{xlab}-{ylab}", **res))
                points_out.append(dict(variant=variant, scheme=scheme, metric=mlab,
                                       pair=f"{xlab}-{ylab}", points=pl))
        axes[i, 0].set_ylabel(f"{mlab}\n(y = M1)", fontsize=9)
    n_pts = len(scheme_points(scheme, rows, chunks, METRICS[0][0]))
    desc = {"all8": f"one point per mouse (n={n_mice})",
            "no_outlier": "per mouse, M271 dropped",
            "extremes": "per mouse, 2 lowest + 2 highest M1",
            "chunks10": f"groups of 10 reaches ({n_pts} points)",
            "chunks5": f"groups of 5 reaches ({n_pts} points)"}[scheme]
    tag = ("GOOD reaches only (useData==1)" if variant == "keep" else "ALL reaches")
    fig.suptitle(f"Rotation-metric correlations — {scheme}: {desc}\n{tag} — "
                 f"every point labelled with its mouse", fontsize=13, y=1.0)
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"report_{TAG}_{scheme}_{variant}.{ext}", dpi=150,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report_{TAG}_{scheme}_{variant}.png/.svg")


# ── all-vs-keep scatter, labelled by metric/scheme ───────────────────────────
def delta_figure(summary):
    idx = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}
    keys = sorted({(k[1], k[2], k[3]) for k in idx if k[0] == "keep"})
    keys = [k for k in keys if ("all", *k) in idx]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(8.4, 7.8))
    lim = 1.06
    ax.plot([-lim, lim], [-lim, lim], color="0.75", lw=1, ls="--", zorder=1)
    ax.axhline(0, color="0.85", lw=0.8, zorder=1); ax.axvline(0, color="0.85", lw=0.8, zorder=1)
    n_flip = sig_a = sig_k = 0
    for k in keys:
        a, b = idx[("all", *k)], idx[("keep", *k)]
        col = {"MLP-M1": C_MLP, "RNN-M1": C_RNN, "RNN-MLP": C_GREEN}[k[2]]
        sa, sk = a["p"] < 0.05, b["p"] < 0.05
        sig_a += sa; sig_k += sk
        n_flip += np.sign(a["r"]) != np.sign(b["r"])
        ax.scatter(a["r"], b["r"], s=44, color=col, alpha=0.85,
                   edgecolor="black" if (sa or sk) else "white", linewidth=0.8, zorder=3)
        if sa or sk:  # only annotate the tests that mattered, else unreadable
            ax.annotate(f"{k[0]}·{k[1]}", (a["r"], b["r"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=5.6, color=col, zorder=4)
    for lab, col in (("MLP-M1", C_MLP), ("RNN-M1", C_RNN), ("RNN-MLP", C_GREEN)):
        ax.scatter([], [], s=44, color=col, label=lab)
    ax.scatter([], [], s=44, facecolor="none", edgecolor="black", label="p<0.05 in either")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("Pearson r — ALL reaches", fontsize=10)
    ax.set_ylabel("Pearson r — GOOD reaches only", fontsize=10)
    ax.set_title(f"Effect of the reach-quality filter on every correlation\n"
                 f"{len(keys)} tests — {n_flip} change sign; "
                 f"{sig_a} sig. before, {sig_k} sig. after", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"report_{TAG}_delta.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report_{TAG}_delta.png/.svg")


# ── per-mouse metric shift ───────────────────────────────────────────────────
def shift_figure(rows):
    """Where each mouse moves when the filter is applied, per metric x system.
    This is the figure that says *which* mice carried the old correlations."""
    a = {r["mouse"]: r for r in rows["all"]}
    k = {r["mouse"]: r for r in rows["keep"]}
    mice = [m for m in MICE if m in a and m in k]
    systems = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP")]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.0 * len(METRICS), 4.6))
    for ax, (mkey, mlab) in zip(axes, METRICS):
        for si, (sysk, syslab) in enumerate(systems):
            for m in mice:
                va, vk = a[m]["vals"][mkey][sysk], k[m]["vals"][mkey][sysk]
                ax.plot([si - 0.16, si + 0.16], [va, vk], color=MCOL[m], lw=1.0,
                        alpha=0.75, zorder=2)
                ax.scatter([si - 0.16], [va], s=16, color=MCOL[m], zorder=3)
                ax.scatter([si + 0.16], [vk], s=34, color=MCOL[m], zorder=3,
                           edgecolor="white", linewidth=0.5)
                ax.annotate(f"M{m}", (si + 0.16, vk), xytext=(4, 0),
                            textcoords="offset points", fontsize=5.8,
                            color=MCOL[m], va="center", zorder=4)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels([s[1] for s in systems], fontsize=9)
        ax.set_title(f"{mlab}\nall → good, per mouse", fontsize=9)
        if mkey == "tangling":
            ax.set_yscale("log")
        ax.tick_params(labelsize=7); ax.margins(x=0.18, y=0.10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    fig.suptitle("Per-mouse metric shift caused by the reach-quality filter "
                 "(small dot = all reaches, large dot = good reaches)", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"report_{TAG}_shift.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report_{TAG}_shift.png/.svg")


def main():
    rows = pickle.load(open(HERE / f"{CACHE}_permouse.pkl", "rb"))
    chunks = {K: pickle.load(open(HERE / f"{CACHE}_chunks_K{K}.pkl", "rb")) for K in (10, 5)}
    for v in VARIANTS:
        print(f"variant '{v}': {len(rows[v])} mice, "
              f"{sum(r['n_reaches'] for r in rows[v])} reaches, "
              f"{len(chunks[10][v])} K=10 chunks, {len(chunks[5][v])} K=5 chunks")

    summary, points_out = [], []
    for variant in VARIANTS:
        ch = {K: chunks[K][variant] for K in (10, 5)}
        for scheme in SCHEMES:
            make_figure(scheme, variant, rows[variant], ch, summary, points_out)
    delta_figure(summary)
    shift_figure(rows)

    json.dump({"summary": summary, "points": points_out,
               "per_mouse": rows},
              open(HERE / JSON_OUT, "w"), indent=1)
    print(f"\nWrote {JSON_OUT} ({len(summary)} correlations, "
          f"{sum(len(p['points']) for p in points_out)} labelled points)")

    # per-mouse table for the write-up
    a = {r["mouse"]: r for r in rows["all"]}
    k = {r["mouse"]: r for r in rows["keep"]}
    print(f"\n{'mouse':<7}{'all':>6}{'keep':>6}{'%':>6}"
          f"{'m1_eig_all':>12}{'m1_eig_keep':>13}{'rnn_all':>9}{'rnn_keep':>10}")
    for m in MICE:
        if m not in a:
            continue
        na, nk = a[m]["n_reaches"], k[m]["n_reaches"] if m in k else 0
        e = lambda d, s: d[m]["vals"]["eigscore"][s] if m in d else float("nan")
        print(f"{m:<7}{na:>6}{nk:>6}{100*nk/na:>5.0f}%"
              f"{e(a,'m1_new'):>12.3f}{e(k,'m1_new'):>13.3f}"
              f"{e(a,'rnn'):>9.3f}{e(k,'rnn'):>10.3f}")


if __name__ == "__main__":
    main()
