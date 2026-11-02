"""
m1_link_dists.py
================
Per-REACH rotation metrics, as distributions rather than as one number per mouse.

Two questions the per-mouse scatter cannot answer:

  1. LEVEL  -- does model rotation land in the same range as M1's? Three overlaid
     histograms over 175 reaches with a two-sample KS test, instead of
     resemblance_levels.py's one |RNN-M1| vs |MLP-M1| comparison per mouse.

  2. COVARIATION WITHIN A MOUSE -- when a reach shows more rotation in M1, does it
     show more in the model? Spearman across that mouse's reaches, so mouse
     identity cannot drive it, then combined across mice (Stouffer). n = 14 to 62
     reaches per mouse rather than 8 mice.

Only the two geometric metrics work on a single reach: circulation (angular
velocity in the top-2 PC plane) and tangling (max Q over the reach's own
timepoints, in 6 PCs). The jPCA-based metrics need >= 3 conditions and cannot be
computed per reach at all.

Reaches are z-scored per unit within reach before PCA, so a reach's metric
reflects its trajectory shape and not its firing-rate scale.

Outputs (figures_mouse_ephys/):
    m1_link_dists.png/.svg     distributions + within-mouse covariation
    m1_link_dists.json         per-reach values, KS tests, per-mouse rho

Run:  cd scripts/mouse_data && <myosuite python> m1_link_dists.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp, spearmanr, norm

from rotation_metrics import _circulation, _tangling
from m1_link_common import load_linked, OUT, MCOL, C_SYS

HERE = Path(__file__).parent
DT = 0.02
SYSKEYS = ("m1", "rnn", "mlp")
METRICS = [("circ", "Circulation  (rad/step, |mean angular velocity| in PC1–2)"),
           ("tangling", "Tangling  (max Q, lower = cleaner flow)")]


def pca_traj(A, k):
    """A (T,D) -> (T,k) top-k PCs of the unit-z-scored reach."""
    Z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    Z = Z - Z.mean(0)
    if Z.shape[1] < k:
        return None
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:k].T


def reach_metrics(A):
    p2, p6 = pca_traj(A, 2), pca_traj(A, 6)
    circ = _circulation([p2])[0] if p2 is not None else np.nan
    tang = _tangling([p6], DT) if p6 is not None else np.nan
    return {"circ": float(circ), "tangling": float(tang)}


def main():
    data = load_linked("keep", min_reaches=8)
    mice = sorted(data, key=int)
    per_reach = {s: {mk: [] for mk, _ in METRICS} for s in SYSKEYS}
    by_mouse = {m: {s: {mk: [] for mk, _ in METRICS} for s in SYSKEYS} for m in mice}

    for m in mice:
        d = data[m]
        for i in range(len(d["gids"])):
            for s in SYSKEYS:
                key = "m1" if s == "m1" else s
                v = reach_metrics(d[key][i])
                for mk, _ in METRICS:
                    per_reach[s][mk].append(v[mk])
                    by_mouse[m][s][mk].append(v[mk])
        print(f"  M{m}: {len(d['gids'])} reaches done")

    out = {"n_reaches": int(sum(len(data[m]['gids']) for m in mice)), "ks": [], "rho": []}

    print("\n1. LEVEL — two-sample KS against M1, pooled over reaches")
    for mk, lab in METRICS:
        a = np.array(per_reach["m1"][mk], float)
        for s in ("rnn", "mlp"):
            b = np.array(per_reach[s][mk], float)
            ok = np.isfinite(a) & np.isfinite(b)
            st, p = ks_2samp(a[ok], b[ok])
            out["ks"].append(dict(metric=mk, system=s, D=float(st), p=float(p),
                                  m1_median=float(np.nanmedian(a)),
                                  sys_median=float(np.nanmedian(b))))
            print(f"   {mk:<9} M1 vs {s.upper():<4} D={st:.3f} p={p:.2e}   "
                  f"median {np.nanmedian(a):.4g} vs {np.nanmedian(b):.4g}")

    print("\n2. COVARIATION — per-reach Spearman within each mouse")
    for mk, _ in METRICS:
        for s in ("rnn", "mlp"):
            zs, line = [], []
            for m in mice:
                x = np.array(by_mouse[m]["m1"][mk], float)
                y = np.array(by_mouse[m][s][mk], float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 6:
                    continue
                rho, p = spearmanr(x[ok], y[ok])
                n = int(ok.sum())
                z = np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(n - 3)
                zs.append(z)
                out["rho"].append(dict(metric=mk, system=s, mouse=m, n=n,
                                       rho=float(rho), p=float(p)))
                line.append(f"M{m}:{rho:+.2f}{'*' if p < 0.05 else ' '}")
            Z = float(np.sum(zs) / np.sqrt(len(zs)))
            p_c = float(2 * norm.sf(abs(Z)))
            out["rho"].append(dict(metric=mk, system=s, mouse="COMBINED",
                                   Z=Z, p=p_c, n_mice=len(zs)))
            print(f"   {mk:<9} M1-{s.upper():<4} {' '.join(line)}   "
                  f"Stouffer Z={Z:+.2f} p={p_c:.3f}")

    figure(per_reach, by_mouse, mice, out)
    json.dump({**out, "per_reach": {s: {k: list(map(float, v)) for k, v in d.items()}
                                    for s, d in per_reach.items()}},
              open(HERE / "m1_link_dists.json", "w"), indent=1)
    print("\nWrote m1_link_dists.json")


def figure(per_reach, by_mouse, mice, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    ksd = {(k["metric"], k["system"]): k for k in out["ks"]}
    rhod = {(r["metric"], r["system"]): r for r in out["rho"] if r["mouse"] == "COMBINED"}

    for row, (mk, lab) in enumerate(METRICS):
        vals = {s: np.array(per_reach[s][mk], float) for s in SYSKEYS}
        allv = np.concatenate([v[np.isfinite(v)] for v in vals.values()])
        log = mk == "tangling"
        if log:
            allv = allv[allv > 0]
            bins = np.logspace(np.log10(np.percentile(allv, .5)),
                               np.log10(np.percentile(allv, 99.5)), 45)
        else:
            bins = np.linspace(np.percentile(allv, .5), np.percentile(allv, 99.5), 45)

        # (a) the three distributions
        ax = axes[row, 0]
        for s in SYSKEYS:
            v = vals[s][np.isfinite(vals[s])]
            ax.hist(v, bins=bins, histtype="step", lw=2, color=C_SYS[s],
                    label=f"{s.upper()}  med={np.median(v):.3g}", density=True, zorder=3)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(lab, fontsize=8)
        ax.set_ylabel("density", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        kr, km = ksd[(mk, "rnn")], ksd[(mk, "mlp")]
        ax.set_title(f"KS vs M1 — RNN D={kr['D']:.2f} p={kr['p']:.1e} · "
                     f"MLP D={km['D']:.2f} p={km['p']:.1e}", fontsize=8.5)

        # (b,c) within-mouse covariation, one panel per architecture
        for j, s in enumerate(("rnn", "mlp"), start=1):
            ax = axes[row, j]
            for m in mice:
                x = np.array(by_mouse[m]["m1"][mk], float)
                y = np.array(by_mouse[m][s][mk], float)
                ok = np.isfinite(x) & np.isfinite(y)
                ax.scatter(x[ok], y[ok], s=13, color=MCOL[m], alpha=.75,
                           label=f"M{m}", zorder=3)
            if log:
                ax.set_xscale("log"); ax.set_yscale("log")
            c = rhod[(mk, s)]
            ax.set_xlabel(f"M1 {mk} per reach", fontsize=8)
            ax.set_ylabel(f"{s.upper()} {mk} per reach", fontsize=8)
            ax.set_title(f"within-mouse Spearman — Stouffer Z={c['Z']:+.2f}, p={c['p']:.3f}",
                         fontsize=8.5,
                         fontweight="bold" if c["p"] < 0.05 else "normal")
            if row == 0 and j == 1:
                ax.legend(fontsize=6, frameon=False, ncol=2)
    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.2, ls="--")
    fig.suptitle("Per-reach rotation metrics — distributions and within-mouse covariation\n"
                 f"{out['n_reaches']} good reaches · one point per reach · "
                 "M1 on the model's time window", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"m1_link_dists.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved m1_link_dists.png/.svg")


if __name__ == "__main__":
    main()
