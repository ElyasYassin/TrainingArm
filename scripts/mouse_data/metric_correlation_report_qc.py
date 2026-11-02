"""
metric_correlation_report_qc.py
===============================
Re-run of metric_correlation_report.py restricted to the manually screened
GOOD reaches (reachQuality.xlsx, useData == 1), plus a like-for-like comparison
against the same analysis on ALL reaches.

Why not just diff against report_summary.json?
    The cached per-mouse values in resemblance_rows_full.pkl came from a
    different entry point (resemblance_levels.py). To make the old/new delta
    attributable to the QC filter *only*, both variants here are recomputed
    from the same traj_by_mouse.pkl through the same code path.
    The cached values are still loaded and printed as a sanity check.

Variants:  all  (409 reaches)  |  keep (185 reaches, useData == 1)
Schemes:   all8, no_outlier, extremes, chunks10, chunks5

Outputs (figures_mouse_ephys/):
    report_qc_<scheme>.png/.svg      keep-variant correlation grids
    report_qc_delta.png/.svg         all-vs-keep effect of the filter
    report_summary_qc.json           every r / p / rho / n, both variants
    REACH_QUALITY_REPORT.md          written by the caller / by hand

Run:  cd scripts/mouse_data && python metric_correlation_report_qc.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_rotation_corr import TIMES, MIN_REACHES
from rotation_metrics import analyse_data
from reach_quality import load_quality

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
C_MLP, C_RNN, C_GREEN = "#ff7f0e", "#1f77b4", "#2ca02c"

METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
PAIRS = [("mlp", "m1_new", "MLP", "M1", C_MLP),
         ("rnn", "m1_new", "RNN", "M1", C_RNN),
         ("rnn", "mlp", "RNN", "MLP", C_GREEN)]
SYSTEMS = ("m1_new", "rnn", "mlp")
SCHEMES = ("all8", "no_outlier", "extremes", "chunks10", "chunks5")
VARIANTS = ("all", "keep")


# ── reach sets ───────────────────────────────────────────────────────────────
def load_traj():
    p = HERE / "traj_by_mouse.pkl"
    if not p.exists():
        raise SystemExit("traj_by_mouse.pkl missing - run metric_correlation_report.py first")
    return pickle.load(open(p, "rb"))


def gid_sets(traj):
    """{variant: {mouse: [gid, ...]}} -- sorted, and only mice with >=MIN_REACHES."""
    qc = load_quality()
    sets = {}
    for variant in VARIANTS:
        d = {}
        for m, reaches in traj.items():
            gids = sorted(reaches)
            if variant == "keep":
                gids = [g for g in gids if qc.get(g) == 1]
            if len(gids) >= MIN_REACHES:
                d[m] = gids
            else:
                print(f"  [{variant}] M{m}: only {len(gids)} reaches -> dropped")
        sets[variant] = d
    return sets


# ── metric computation ───────────────────────────────────────────────────────
def _analyse(traj, m, gids):
    """Run the 5-metric pipeline for one mouse over an explicit reach list."""
    vals, diag = {}, {}
    for sysk in SYSTEMS:
        r = analyse_data({i: traj[m][g][sysk] for i, g in enumerate(gids)}, TIMES)
        if r is None:
            return None, None
        for mk, _ in METRICS:
            vals.setdefault(mk, {})[sysk] = float(r[mk])
        diag[sysk] = {"r2_full": float(r["r2_full"]), "n_total": int(r["n_total"])}
    return vals, diag


def per_mouse_rows(traj, sets):
    cache = HERE / "qc_permouse.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for variant in VARIANTS:
        rows = []
        print(f"\nper-mouse metrics [{variant}]:")
        for m in sorted(sets[variant], key=int):
            gids = sets[variant][m]
            vals, diag = _analyse(traj, m, gids)
            if vals is None:
                print(f"  M{m}: analyse_data returned None -> skipped"); continue
            rows.append({"mouse": m, "n_reaches": len(gids), "vals": vals, "diag": diag})
            print(f"  M{m}: n={len(gids):>3}  m1_eig={vals['eigscore']['m1_new']:.3f} "
                  f"rnn_eig={vals['eigscore']['rnn']:.3f} mlp_eig={vals['eigscore']['mlp']:.3f}")
        out[variant] = rows
    pickle.dump(out, cache.open("wb"))
    return out


def chunk_rows(traj, sets, K):
    cache = HERE / f"qc_chunks_K{K}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for variant in VARIANTS:
        pts = []
        print(f"\nchunk metrics [{variant}, K={K}]:")
        for m in sorted(sets[variant], key=int):
            gids = sets[variant][m]
            n_ch = len(gids) // K
            for c in range(n_ch):
                chunk = gids[c * K:(c + 1) * K]
                vals, _ = _analyse(traj, m, chunk)
                if vals is not None:
                    pts.append({"mouse": m, "vals": vals})
            print(f"  M{m}: {n_ch} chunk(s) of {K}  (from {len(gids)} reaches)")
        out[variant] = pts
    pickle.dump(out, cache.open("wb"))
    return out


# ── correlation panels ───────────────────────────────────────────────────────
def corr(pts, mkey, xk, yk):
    x = np.array([p["vals"][mkey][xk] for p in pts], float)
    y = np.array([p["vals"][mkey][yk] for p in pts], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None, x, y, ok
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    return dict(r=float(r), p=float(p), rho=float(rho), p_rho=float(ps), n=int(len(x))), x, y, ok


def panel(ax, pts, mkey, xk, yk, xlab, ylab, color, colour_by_mouse=False):
    res, x, y, ok = corr(pts, mkey, xk, yk)
    if res is None:
        ax.text(0.5, 0.5, f"n<3", ha="center", va="center"); ax.set_axis_off(); return None
    if colour_by_mouse:
        mice = sorted({p["mouse"] for p in pts}, key=int)
        cm = {mm: plt.cm.tab10(i % 10) for i, mm in enumerate(mice)}
        ax.scatter(x, y, c=[cm[p["mouse"]] for p, o in zip(pts, ok) if o], s=22, alpha=0.8, zorder=3)
    else:
        ax.scatter(x, y, s=48, color=color, edgecolor="white", linewidth=0.6, zorder=3)
    sl, ic = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()])
    ax.plot(xs, sl * xs + ic, color=color if res["p"] < 0.05 else "0.6", lw=1.6, zorder=2)
    ax.set_xlabel(xlab, fontsize=8); ax.set_ylabel(ylab, fontsize=8)
    ax.set_title(f"{xlab}v{ylab}: r={res['r']:+.2f} p={res['p']:.3f} | "
                 f"ρ={res['rho']:+.2f} n={res['n']}", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    return res


def scheme_points(scheme, rows, chunks, mkey=None):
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


def make_figure(scheme, variant, rows, chunks, summary):
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(12, 3.0 * len(METRICS)))
    n_mice = len({r["mouse"] for r in rows})
    for i, (mkey, mlab) in enumerate(METRICS):
        pts = scheme_points(scheme, rows, chunks, mkey)
        for j, (xk, yk, xlab, ylab, color) in enumerate(PAIRS):
            res = panel(axes[i, j], pts, mkey, xk, yk, xlab, ylab, color,
                        colour_by_mouse=scheme.startswith("chunks"))
            if res:
                summary.append(dict(variant=variant, scheme=scheme, metric=mlab,
                                    pair=f"{xlab}-{ylab}", **res))
        axes[i, 0].set_ylabel(f"{mlab}\n(y = M1)", fontsize=9)
    desc = {"all8": f"one point per mouse (n={n_mice})",
            "no_outlier": "per mouse, M271 dropped",
            "extremes": "per mouse, 2 lowest + 2 highest M1",
            "chunks10": "groups of 10 reaches, coloured by mouse",
            "chunks5": "groups of 5 reaches, coloured by mouse"}[scheme]
    tag = "GOOD reaches only (useData==1)" if variant == "keep" else "all reaches"
    fig.suptitle(f"Rotation-metric correlations — {scheme}: {desc}\n{tag}", fontsize=13, y=1.0)
    plt.tight_layout()
    if variant == "keep":
        for ext in ("png", "svg"):
            plt.savefig(OUT / f"report_qc_{scheme}.{ext}", dpi=170, bbox_inches="tight")
        print(f"Saved report_qc_{scheme}.png/.svg")
    plt.close(fig)


def delta_figure(summary):
    """all-vs-keep Pearson r for every scheme x metric x pair."""
    idx = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}
    keys = sorted({(k[1], k[2], k[3]) for k in idx if k[0] == "keep"})
    keys = [k for k in keys if ("all", *k) in idx]
    if not keys:
        return
    r_all = [idx[("all", *k)]["r"] for k in keys]
    r_keep = [idx[("keep", *k)]["r"] for k in keys]
    sig_all = [idx[("all", *k)]["p"] < 0.05 for k in keys]
    sig_keep = [idx[("keep", *k)]["p"] < 0.05 for k in keys]

    fig, ax = plt.subplots(figsize=(7.2, 6.8))
    lim = 1.05
    ax.plot([-lim, lim], [-lim, lim], color="0.75", lw=1, ls="--", zorder=1)
    ax.axhline(0, color="0.85", lw=0.8, zorder=1); ax.axvline(0, color="0.85", lw=0.8, zorder=1)
    for ra, rk, sa, sk, k in zip(r_all, r_keep, sig_all, sig_keep, keys):
        col = {"MLP-M1": C_MLP, "RNN-M1": C_RNN, "RNN-MLP": C_GREEN}[k[2]]
        ax.scatter(ra, rk, s=46, color=col, alpha=0.85,
                   edgecolor="black" if (sa or sk) else "white", linewidth=0.8, zorder=3)
    for lab, col in (("MLP-M1", C_MLP), ("RNN-M1", C_RNN), ("RNN-MLP", C_GREEN)):
        ax.scatter([], [], s=46, color=col, label=lab)
    ax.scatter([], [], s=46, facecolor="none", edgecolor="black", label="p<0.05 in either")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("Pearson r — ALL reaches", fontsize=10)
    ax.set_ylabel("Pearson r — GOOD reaches only", fontsize=10)
    n_flip = sum(1 for a, b in zip(r_all, r_keep) if np.sign(a) != np.sign(b))
    ax.set_title(f"Effect of the reach-quality filter on every correlation\n"
                 f"{len(keys)} tests — {n_flip} change sign; "
                 f"{sum(sig_all)} sig. before, {sum(sig_keep)} sig. after", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"report_qc_delta.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("Saved report_qc_delta.png/.svg")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    traj = load_traj()
    qc = load_quality()
    print(f"QC sheet: {len(qc)} reaches, {sum(qc.values())} good")
    sets = gid_sets(traj)
    for v in VARIANTS:
        tot = sum(len(g) for g in sets[v].values())
        print(f"  variant '{v}': {len(sets[v])} mice, {tot} reaches")

    rows = per_mouse_rows(traj, sets)
    chunks = {K: chunk_rows(traj, sets, K) for K in (10, 5)}

    summary = []
    for variant in VARIANTS:
        ch = {K: chunks[K][variant] for K in (10, 5)}
        for scheme in SCHEMES:
            make_figure(scheme, variant, rows[variant], ch, summary)
    delta_figure(summary)

    json.dump({"summary": summary,
               "per_mouse": {v: rows[v] for v in VARIANTS}},
              open(HERE / "report_summary_qc.json", "w"), indent=1)
    print(f"\nWrote report_summary_qc.json ({len(summary)} correlation rows)")

    # ── printed comparison, M1 pairs only ────────────────────────────────────
    idx = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}
    print(f"\n{'scheme':<10}{'metric':<13}{'pair':<9}"
          f"{'r_all':>7}{'p_all':>7}{'n_all':>6}  |{'r_keep':>8}{'p_keep':>8}{'n_keep':>7}  {'flip':>5}")
    for scheme in SCHEMES:
        for _, mlab in METRICS:
            for pair in ("MLP-M1", "RNN-M1", "RNN-MLP"):
                a, k = idx.get(("all", scheme, mlab, pair)), idx.get(("keep", scheme, mlab, pair))
                if not (a and k):
                    continue
                flip = "SIGN" if np.sign(a["r"]) != np.sign(k["r"]) else ""
                star = "*" if (a["p"] < 0.05) != (k["p"] < 0.05) else ""
                print(f"{scheme:<10}{mlab:<13}{pair:<9}"
                      f"{a['r']:>+7.2f}{a['p']:>7.3f}{a['n']:>6}  |"
                      f"{k['r']:>+8.2f}{k['p']:>8.3f}{k['n']:>7}  {flip+star:>5}")

    # cached values from the previous report, as a sanity check
    old = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
    print("\nsanity check — eigscore per mouse (cached prev report vs recomputed):")
    print(f"{'mouse':<7}{'sys':<9}{'cached':>8}{'all':>8}{'keep':>8}")
    new_all = {r["mouse"]: r for r in rows["all"]}
    new_keep = {r["mouse"]: r for r in rows["keep"]}
    for o in old:
        m = o["mouse"]
        for sysk in SYSTEMS:
            c = o["vals"]["eigscore"].get(sysk, np.nan)
            a = new_all.get(m, {}).get("vals", {}).get("eigscore", {}).get(sysk, np.nan)
            k = new_keep.get(m, {}).get("vals", {}).get("eigscore", {}).get(sysk, np.nan)
            print(f"{m:<7}{sysk:<9}{c:>8.3f}{a:>8.3f}{k:>8.3f}")


if __name__ == "__main__":
    main()
