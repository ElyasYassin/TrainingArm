"""
reach_all_metrics.py
====================
All five rotation metrics at REACH grain, then the within-mouse model-vs-M1
correlation for each one.

Why this file exists. analyse_data computes r2_skew / eigscore / antisym from a
jPCA fit across >= 3 conditions, so those three have had no per-reach version
and every reach-grain analysis so far ran on circ and tangling alone. But the
quantity underneath them -- the dynamics matrix A relating a trajectory to its
own derivative -- is estimable from ONE reach: 6 PCs give A 36 free parameters
(15 for the skew fit) against 49 timepoints. So all five can be defined per
reach, and this file does that.

READ THIS BEFORE QUOTING THE NUMBERS. The per-reach r2_skew / eigscore /
antisym are NOT the report's values at a smaller grain. They are a different
estimator of the same idea:

  report      A fit on X, Xd pooled over the conditions of a block, in PCs
              computed across conditions, after subtracting the cross-condition
              mean. Rotation = structure SHARED across reaches.
  here        A fit on one reach's own X, Xd, in that reach's own PCs, with no
              cross-condition mean to subtract (with one condition it would
              zero the trajectory). Rotation = structure WITHIN one reach.

The skew fit itself is jPCA's own skew_sym_regress, so that part is identical.
circ and tangling are unchanged from arch_link_reach_corr.py and ARE the same
quantity as before.

Systems: M1, the four architectures, and the 18-dim kinematic input, because the
kinematics turned out to be the interesting comparison (kin_tangling_link.py).

Outputs:
    reach_all_metrics.json          per-reach values + per-mouse correlations
    figures_mouse_ephys/reach_all_metrics_heat.png
    figures_mouse_ephys/reach_all_M<mouse>.png     one file per mouse

Run:  cd scripts/mouse_data && conda run -n myosuite python reach_all_metrics.py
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
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr, spearmanr, norm

from jPCA.regression import skew_sym_regress

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_metrics import _circulation, _tangling, EPS      # noqa: E402
from reach_quality import keep_gids                            # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL                 # noqa: E402

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
           ("antisym", "Antisymmetry"), ("circ", "Circulation"),
           ("tangling", "Tangling")]
EXTRA = [("r2_full", "R2_full")]          # carried for fit quality, not correlated
SYSTEMS = [t for t, _ in ARCHS] + ["kin"]
T_FIXED, NUM_PCS = 50, 6
DT = 0.6 / (T_FIXED - 1)
MIN_REACHES, MIN_PAIRS = 8, 6
OUT = HERE / "reach_all_metrics.json"   # re-pointed in main() for --variant all

# --variant all drops the reach-quality screen, which is the only way M159 (3 of
# 43 reaches pass) and M164 (7 of 14) reach the MIN_REACHES floor. Keep it as a
# sensitivity check, never as the headline: the screen is what killed the old
# M1<->model correlations, so the unfiltered set is known to manufacture them.
VARIANT = "keep"
SUFFIX = ""


# Per-unit z-scoring before PCA. With NORMALIZE = False the PCs follow raw
# variance, so the loudest units dominate.
#
# NOTE THE ASYMMETRY: M1 arrives from traj_by_mouse_aligned.pkl ALREADY z-scored
# per neuron within reach (verified: per-unit mean 0.000, sd 1.000), so turning
# this off changes only the networks and the kinematics. Raw hidden-unit sds
# span 0.015-0.9 and raw kinematic sds reach 8.1 with non-zero means.
NORMALIZE = True


def pca_traj(A, k):
    """(T,D) -> (T,k) top-k PCs of the reach, unit-z-scored unless NORMALIZE is off."""
    if NORMALIZE:
        Z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    else:
        Z = np.asarray(A, float)
    Z = Z - Z.mean(0)
    if Z.shape[1] < k:
        return None
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:k].T


def reach_metrics(A):
    """All five metrics from a single (T,D) trajectory."""
    out = {k: np.nan for k, _ in METRICS + EXTRA}
    p2, p6 = pca_traj(A, 2), pca_traj(A, NUM_PCS)
    if p2 is not None:
        out["circ"] = float(_circulation([p2])[0])
    if p6 is None:
        return out
    out["tangling"] = float(_tangling([p6], DT))

    # dynamics matrix on this reach alone -- same X, Xd convention as
    # analyse_data (undivided differences, PCs of the reach)
    X, Xd = p6[:-1], np.diff(p6, axis=0)
    SS = float(np.sum((Xd - Xd.mean(0, keepdims=True)) ** 2))
    if SS <= EPS:
        return out
    M_lstq, *_ = np.linalg.lstsq(X, Xd, rcond=None)
    M_skew = skew_sym_regress(X, Xd)
    out["r2_full"] = 1.0 - float(np.sum((Xd - X @ M_lstq) ** 2)) / SS
    out["r2_skew"] = 1.0 - float(np.sum((Xd - X @ M_skew.T) ** 2)) / SS

    A_ = M_lstq.T
    S, Asym = 0.5 * (A_ + A_.T), 0.5 * (A_ - A_.T)
    nA, nS = float(np.sum(Asym ** 2)), float(np.sum(S ** 2))
    out["antisym"] = nA / (nA + nS) if (nA + nS) > EPS else np.nan
    lam = np.linalg.eigvals(A_)
    den = float(np.sum(np.abs(lam.real) + np.abs(lam.imag)))
    out["eigscore"] = float(np.sum(np.abs(lam.imag)) / den) if den > EPS else np.nan
    return out


def load():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    data = {}
    for m in sorted(v2, key=int):
        gids = sorted(g for g in v2[m]
                      if (VARIANT == "all" or g in keep)
                      and g in al.get(m, {}) and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            print(f"   dropped M{m}: {len(gids)} reaches < {MIN_REACHES}")
            continue
        rec = {}
        for s in ["m1"] + SYSTEMS:
            src, key = ((al[m], "m1_new") if s == "m1" else
                        (wk[m], "kin") if s == "kin" else (v2[m], s))
            vals = [reach_metrics(np.asarray(src[g][key], float)) for g in gids]
            rec[s] = {k: np.array([v[k] for v in vals], float)
                      for k, _ in METRICS + EXTRA}
        data[m] = rec
        print(f"   M{m:<4} {len(gids):>3} reaches done")
    return data


def corr(data, m, mk, a, b):
    x, y = data[m][a][mk], data[m][b][mk]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_PAIRS:
        return None
    r, pr = pearsonr(x[ok], y[ok])
    rho, ps = spearmanr(x[ok], y[ok])
    if not np.isfinite(r):
        return None
    return dict(mouse=m, n=int(ok.sum()), r=float(r), p_pearson=float(pr),
                rho=float(rho) if np.isfinite(rho) else None,
                p_spearman=float(ps) if np.isfinite(ps) else None)


def stouffer(rows):
    zs = [np.arctanh(np.clip(r["r"], -.999, .999)) * np.sqrt(r["n"] - 3) for r in rows]
    Z = float(np.sum(zs) / np.sqrt(len(zs)))
    return Z, float(2 * norm.sf(abs(Z)))


def heat_figure(res, mice, ref):
    """mice x arch, one panel per metric, for model-vs-<ref>."""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.6 * len(METRICS), 4.3))
    for i, (mk, mlab) in enumerate(METRICS):
        ax = axes[i]
        R = np.full((len(mice), len(ARCHS)), np.nan)
        P = np.ones_like(R)
        for j, m in enumerate(mice):
            for k, (tag, _) in enumerate(ARCHS):
                g = res.get((mk, m, tag, ref))
                if g:
                    R[j, k], P[j, k] = g["r"], g["p_pearson"]
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for j in range(R.shape[0]):
            for k in range(R.shape[1]):
                if not np.isfinite(R[j, k]):
                    continue
                ax.text(k, j, f"{R[j, k]:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(R[j, k]) > .55 else "#222222",
                        fontweight="bold" if P[j, k] < .05 else "normal")
                if P[j, k] < .05:
                    ax.add_patch(Rectangle((k - .5, j - .5), 1, 1, fill=False,
                                           edgecolor="#111111", lw=1.6, zorder=4))
        ax.set_xticks(range(len(ARCHS)))
        ax.set_xticklabels([a for _, a in ARCHS], fontsize=8)
        ax.set_yticks(range(len(mice)))
        ax.set_yticklabels([f"M{m}" for m in mice] if i == 0 else [], fontsize=8)
        ax.set_title(mlab, fontsize=10)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=.012, pad=.012)
    cb.set_label(f"within-mouse Pearson r, model vs {ref.upper()}", fontsize=8)
    nsig = sum(1 for k, v in res.items() if k[3] == ref and v["p_pearson"] < .05)
    ntot = sum(1 for k in res if k[3] == ref)
    fig.suptitle(f"All five metrics at REACH grain — model vs {ref.upper()} within each mouse\n"
                 f"boxed = p < 0.05: {nsig}/{ntot} · r2_skew/eigscore/antisym are "
                 "single-reach dynamics fits, not the report's across-condition estimator",
                 fontsize=12, y=1.12)
    stem = f"reach_all_metrics_heat_{ref}{SUFFIX}"
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def mouse_figure(data, res, m, ref):
    fig, axes = plt.subplots(len(METRICS), len(ARCHS),
                             figsize=(3.15 * len(ARCHS), 2.75 * len(METRICS)),
                             squeeze=False)
    for i, (mk, mlab) in enumerate(METRICS):
        for j, (tag, alab) in enumerate(ARCHS):
            ax = axes[i][j]
            x, y = data[m][ref][mk], data[m][tag][mk]
            ok = np.isfinite(x) & np.isfinite(y)
            ax.scatter(x[ok], y[ok], s=32, color=MCOL[m], alpha=.85, lw=0, zorder=3)
            g = res.get((mk, m, tag, ref))
            if g and ok.sum() >= MIN_PAIRS:
                b, a = np.polyfit(x[ok], y[ok], 1)
                xs = np.linspace(x[ok].min(), x[ok].max(), 2)
                ax.plot(xs, a + b * xs, color="#333333", lw=1.2, zorder=4,
                        ls="-" if g["p_pearson"] < .05 else "--")
            ttl = f"{mlab} · {alab}"
            if g:
                ttl += (f"\nr={g['r']:+.2f}{'*' if g['p_pearson'] < .05 else ''} · "
                        f"rho={g['rho']:+.2f} · n={g['n']}")
            ax.set_title(ttl, fontsize=8.5,
                         fontweight="bold" if g and g["p_pearson"] < .05 else "normal")
            ax.set_xlabel(f"{ref.upper()} {mlab}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"model {mlab}", fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    n = int(np.isfinite(data[m]["m1"]["circ"]).sum())
    fig.suptitle(f"M{m} only — all five metrics per reach, model vs {ref.upper()} "
                 f"· n={n} reaches\nsolid fit = p < 0.05 · r2_skew/eigscore/antisym "
                 "are single-reach dynamics fits", fontsize=12)
    plt.tight_layout()
    stem = f"reach_all_M{m}_{ref}{SUFFIX}"
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def main():
    global VARIANT, SUFFIX, OUT
    if "--variant" in sys.argv:
        VARIANT = sys.argv[sys.argv.index("--variant") + 1]
    if VARIANT == "all":
        SUFFIX = "_allreaches"
        OUT = HERE / "reach_all_metrics_allreaches.json"
    print(f"variant={VARIANT}")
    print("computing all five metrics per reach for M1, 4 architectures, kinematics")
    data = load()
    mice = sorted(data, key=int)

    res = {}
    for ref in ("m1", "kin"):
        for mk, _ in METRICS:
            for m in mice:
                for tag, _ in ARCHS:
                    g = corr(data, m, mk, tag, ref)
                    if g:
                        res[(mk, m, tag, ref)] = g

    for ref in ("m1", "kin"):
        print(f"\n{'='*78}\nMODEL vs {ref.upper()} — within-mouse across reaches "
              f"(Pearson r)\n{'='*78}")
        for mk, mlab in METRICS:
            print(f"\n  {mlab}")
            print(f"    {'mouse':7s}{'n':>4}   " +
                  "".join(f"{a:>12s}" for _, a in ARCHS))
            for m in mice:
                got = [res.get((mk, m, t, ref)) for t, _ in ARCHS]
                if not any(got):
                    continue
                n = next(g["n"] for g in got if g)
                line = f"    M{m:<6}{n:>4}   "
                for g in got:
                    line += (f"{g['r']:>+11.2f}" + ("*" if g["p_pearson"] < .05 else " ")
                             if g else f"{'--':>12s}")
                print(line)
            for tag, alab in ARCHS:
                rows = [res[(mk, m, tag, ref)] for m in mice if (mk, m, tag, ref) in res]
                if rows:
                    Z, p = stouffer(rows)
                    print(f"      {alab:<9s} median r={np.median([r['r'] for r in rows]):+.2f}  "
                          f"{sum(r['r'] > 0 for r in rows)}/{len(rows)} > 0   "
                          f"Stouffer Z={Z:+.2f} p={p:.3f}" + ("*" if p < .05 else ""))

    for ref in ("m1", "kin"):
        heat_figure(res, mice, ref)
        for m in mice:
            mouse_figure(data, res, m, ref)

    json.dump({"note": "r2_skew/eigscore/antisym are single-reach dynamics fits, "
                       "not the across-condition jPCA estimator used in the report",
               "min_reaches": MIN_REACHES,
               # v already carries "mouse"; passing it again is a duplicate kwarg
               "correlations": [dict(metric=k[0], arch=k[2], ref=k[3], **v)
                                for k, v in res.items()],
               "points": {m: {s: {k: list(map(float, v)) for k, v in d.items()}
                              for s, d in data[m].items()} for m in mice}},
              OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
