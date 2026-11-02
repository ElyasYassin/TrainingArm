"""
m1_link_encoding.py
===================
Does the RNN/MLP hidden state explain M1 activity BEYOND what the kinematics
already explain?

This is the direct form of the question the rotation-metric correlations only
approach obliquely. Both M1 and the hidden states are driven by the same reach,
so any raw similarity between them is explained by the kinematics alone and says
nothing about shared dynamics. The test that means something is nested:

    model K :  M1 unit  ~  kinematics (18 dims)
    model KH:  M1 unit  ~  kinematics (18 dims) + hidden-state PCs (10 dims)
    delta_R2 =  R2(KH) - R2(K)          per M1 unit, cross-validated

Everything is cross-validated by held-out REACH (never by timepoint -- adjacent
timepoints within a reach are trivially predictable from each other, and a
timepoint split would inflate every number here). Ridge penalty is chosen by an
inner CV on the training reaches only, separately for each model family, and the
hidden-state PCA is fit on training reaches only.

Null
----
Permute which reach's hidden state is paired with which reach's M1, within mouse,
keeping the kinematics correctly paired. This destroys the trial-by-trial
correspondence while preserving every marginal property of both populations --
the hidden states still have their real temporal structure and the same overall
distribution. delta_R2 above this null is evidence of a real link.

Unit of analysis: the M1 unit (862 of them across 6 mice), not the mouse.
Aggregation across mice is done on per-mouse medians, so a mouse with 265 units
cannot outvote one with 48.

Outputs (figures_mouse_ephys/):
    m1_link_encoding.png/.svg      delta_R2 histograms, observed vs null
    m1_link_encoding.json          per-unit and per-mouse numbers

Run:  cd scripts/mouse_data && <myosuite python> m1_link_encoding.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from m1_link_common import (load_linked, flat, zscore_cols, drop_dead_units,
                            OUT, MCOL, C_RNN, C_MLP)

HERE = Path(__file__).parent
N_HIDDEN_PC = 10                       # hidden dims offered to the nested model
ALPHAS = np.array([1e0, 1e1, 1e2, 1e3, 1e4])
N_FOLD, N_INNER = 5, 4
N_PERM = 50
RNG = np.random.default_rng(0)


# ── ridge, closed form, all units at once ────────────────────────────────────
def ridge_fit(X, Y, alpha):
    """X (n,f) already centred/scaled, Y (n,u) centred. Returns W (f,u)."""
    G = X.T @ X
    G.flat[:: G.shape[0] + 1] += alpha
    return np.linalg.solve(G, X.T @ Y)


def r2_per_unit(Y, P):
    """R2 against the mean of the held-out data itself, per column."""
    ss_res = ((Y - P) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / np.where(ss_tot < 1e-12, np.nan, ss_tot)


def cv_r2(feats, Y, folds, T):
    """
    Out-of-fold predictions for every sample, then one R2 per unit.
    feats: callable(train_reach_idx, test_reach_idx) -> (Xtr, Xte)
           so PCA/scaling can be fit on training reaches only.
    """
    P = np.empty_like(Y)
    for tr_r, te_r in folds:
        Xtr, Xte = feats(tr_r, te_r)
        tr = np.concatenate([np.arange(r * T, (r + 1) * T) for r in tr_r])
        te = np.concatenate([np.arange(r * T, (r + 1) * T) for r in te_r])
        Ytr, Yte = Y[tr], Y[te]
        ymu = Ytr.mean(0)

        # inner CV over alpha, on the training reaches only
        inner = np.array_split(RNG.permutation(len(tr_r)), N_INNER)
        best, best_score = ALPHAS[0], -np.inf
        for a in ALPHAS:
            sc = []
            for k in range(N_INNER):
                i_te_r = tr_r[inner[k]]
                i_tr_r = np.setdiff1d(tr_r, i_te_r)
                if len(i_tr_r) < 2 or len(i_te_r) < 1:
                    continue
                iXtr, iXte = feats(i_tr_r, i_te_r)
                itr = np.concatenate([np.arange(r * T, (r + 1) * T) for r in i_tr_r])
                ite = np.concatenate([np.arange(r * T, (r + 1) * T) for r in i_te_r])
                iy = Y[itr].mean(0)
                W = ridge_fit(iXtr, Y[itr] - iy, a)
                sc.append(np.nanmean(r2_per_unit(Y[ite], iXte @ W + iy)))
            if sc and np.mean(sc) > best_score:
                best_score, best = float(np.mean(sc)), a
        W = ridge_fit(Xtr, Ytr - ymu, best)
        P[te] = Xte @ W + ymu
    return r2_per_unit(Y, P)


# ── feature builders ─────────────────────────────────────────────────────────
def make_feats(kin, hid=None, n_pc=N_HIDDEN_PC):
    """
    Returns feats(tr_r, te_r) -> (Xtr, Xte).
    Scaling and the hidden-state PCA are fit on the training reaches only.
    hid=None gives the kinematics-only model.
    """
    R, T, _ = kin.shape
    cache = {}          # the same fold split is asked for once per alpha

    def feats(tr_r, te_r):
        key = (tr_r.tobytes(), te_r.tobytes())
        if key in cache:
            return cache[key]

        def rows(idx):
            return np.concatenate([np.arange(r * T, (r + 1) * T) for r in idx])
        tr, te = rows(tr_r), rows(te_r)
        K = flat(kin)
        Xtr, mu, sd = zscore_cols(K[tr])
        Xte = (K[te] - mu) / sd
        if hid is not None:
            H = flat(hid)
            Htr, hmu, hsd = zscore_cols(H[tr])
            Hte = (H[te] - hmu) / hsd
            # PCA on training reaches only
            _, _, Vt = np.linalg.svd(Htr - Htr.mean(0), full_matrices=False)
            V = Vt[:n_pc].T
            Xtr = np.hstack([Xtr, Htr @ V])
            Xte = np.hstack([Xte, Hte @ V])
        cache[key] = (Xtr, Xte)
        return cache[key]

    return feats


def m1_pcs(m1, k=6):
    """
    Top-k PCs of the M1 population as the prediction target.

    Predicting one M1 unit on a single trial is close to hopeless -- 10 ms bins
    of a single unit's spiking are mostly Poisson noise, which is why the
    per-unit R2 from kinematics comes out at ~0 and leaves delta_R2 with no
    ceiling to work against. The population PCs average that noise away and give
    the test something to detect.

    The PCs are defined on all of a mouse's reaches. That is a target definition
    only: it never sees the kinematics or the hidden states, and both nested
    models predict the identical target, so delta_R2 stays a fair comparison.
    The predictors remain strictly fold-honest.
    """
    X = flat(m1)
    X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T


def analyse_mouse(d, sysk, rng, target="units"):
    kin, hid = d["kin"], d[sysk]
    R, T = kin.shape[0], kin.shape[1]
    if target == "pcs":
        Y, keep = m1_pcs(d["m1"]), None
    else:
        Y, keep = drop_dead_units(flat(d["m1"]))
    folds_idx = np.array_split(rng.permutation(R), N_FOLD)
    folds = [(np.setdiff1d(np.arange(R), f), f) for f in folds_idx if len(f)]

    r2_k = cv_r2(make_feats(kin), Y, folds, T)
    r2_kh = cv_r2(make_feats(kin, hid), Y, folds, T)
    delta = r2_kh - r2_k

    null = np.empty((N_PERM, Y.shape[1]))
    for p in range(N_PERM):
        perm = rng.permutation(R)
        while np.any(perm == np.arange(R)) and R > 2:      # no reach paired with itself
            perm = rng.permutation(R)
        null[p] = cv_r2(make_feats(kin, hid[perm]), Y, folds, T) - r2_k
    return dict(r2_kin=r2_k, r2_kin_hidden=r2_kh, delta=delta, null=null,
                n_units=int(Y.shape[1]), n_reaches=int(R), unit_keep=keep)


# ── figure ───────────────────────────────────────────────────────────────────
def figure(res, mice):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for row, sysk in enumerate(("rnn", "mlp")):
        col = C_RNN if sysk == "rnn" else C_MLP
        lab = sysk.upper()
        alld = np.concatenate([res[m][sysk]["delta"] for m in mice])
        alln = np.concatenate([res[m][sysk]["null"].ravel() for m in mice])

        # (a) pooled delta_R2 vs null
        ax = axes[row, 0]
        lo = float(np.nanpercentile(np.concatenate([alld, alln]), 0.5))
        hi = float(np.nanpercentile(np.concatenate([alld, alln]), 99.5))
        bins = np.linspace(lo, hi, 60)
        ax.hist(alln, bins=bins, color="0.75", label=f"null (shuffled reach pairing), n={alln.size}",
                density=True, zorder=2)
        ax.hist(alld, bins=bins, color=col, alpha=0.75, label=f"observed, n={alld.size} units",
                density=True, zorder=3)
        ax.axvline(0, color="black", lw=0.9, ls="--", zorder=4)
        ax.axvline(np.nanmedian(alld), color=col, lw=1.8, zorder=5)
        ax.axvline(np.nanmedian(alln), color="0.35", lw=1.4, zorder=5)
        ax.set_xlabel(f"ΔR²  =  R²(kin + {lab}) − R²(kin)", fontsize=9)
        ax.set_ylabel(f"{lab}\ndensity", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
        ax.set_title(f"{lab}: per-unit gain over kinematics", fontsize=10)

        # (b) per-mouse observed vs null median
        ax = axes[row, 1]
        for i, m in enumerate(mice):
            o = float(np.nanmedian(res[m][sysk]["delta"]))
            n = float(np.nanmedian(res[m][sysk]["null"]))
            ax.plot([i - .17, i + .17], [n, o], color=MCOL[m], lw=1.2, zorder=2)
            ax.scatter([i - .17], [n], s=20, color="0.6", zorder=3)
            ax.scatter([i + .17], [o], s=44, color=MCOL[m], zorder=3,
                       edgecolor="white", linewidth=.6)
            ax.annotate(f"M{m}", (i + .17, o), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=MCOL[m], va="center")
        ax.axhline(0, color="black", lw=.9, ls="--")
        ax.set_xticks(range(len(mice))); ax.set_xticklabels([f"M{m}" for m in mice], fontsize=8)
        ax.set_ylabel("median ΔR²", fontsize=9)
        ax.set_title("per mouse: null (grey) → observed", fontsize=10)

        # (c) how much any of this explains at all
        ax = axes[row, 2]
        rk = np.concatenate([res[m][sysk]["r2_kin"] for m in mice])
        rkh = np.concatenate([res[m][sysk]["r2_kin_hidden"] for m in mice])
        ax.scatter(rk, rkh, s=7, color=col, alpha=.45, zorder=3)
        lim = [min(np.nanmin(rk), np.nanmin(rkh)), max(np.nanmax(rk), np.nanmax(rkh))]
        ax.plot(lim, lim, color="0.5", lw=1, ls="--", zorder=2)
        ax.set_xlabel("R² from kinematics alone", fontsize=9)
        ax.set_ylabel(f"R² from kinematics + {lab}", fontsize=9)
        frac = float(np.mean(rkh > rk))
        ax.set_title(f"{frac*100:.0f}% of units improve", fontsize=10)

    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.2, ls="--")
    fig.suptitle("Does the hidden state explain M1 beyond the kinematics it was computed from?\n"
                 "cross-validated by held-out reach · good reaches (useData==1) · "
                 "M1 on the model's time window", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"m1_link_encoding.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved m1_link_encoding.png/.svg")


def run_pc_target(data, mice):
    """Same nested test with the M1 population PCs as the target."""
    rng = np.random.default_rng(2)
    print("\n=== target: top-6 M1 population PCs (per-unit R2 is at the noise floor) ===")
    out = []
    for m in mice:
        for sysk in ("rnn", "mlp"):
            r = analyse_mouse(data[m], sysk, rng, target="pcs")
            d, nl = r["delta"], r["null"]
            p = float((np.sum(nl.mean(1) >= d.mean()) + 1) / (nl.shape[0] + 1))
            out.append(dict(mouse=m, system=sysk,
                            r2_kin=float(np.nanmean(r["r2_kin"])),
                            r2_kin_hidden=float(np.nanmean(r["r2_kin_hidden"])),
                            delta=float(np.nanmean(d)),
                            null=float(np.nanmean(nl)), p=p))
            print(f"  M{m:<4} {sysk.upper():<4} R2kin={np.nanmean(r['r2_kin']):+.3f} "
                  f"R2kin+hid={np.nanmean(r['r2_kin_hidden']):+.3f}  "
                  f"dR2={np.nanmean(d):+.4f}  null={np.nanmean(nl):+.4f}  p={p:.3f}")
    for sysk in ("rnn", "mlp"):
        rs = [o for o in out if o["system"] == sysk]
        o = np.array([r["delta"] for r in rs]); n = np.array([r["null"] for r in rs])
        st, p = wilcoxon(o, n)
        print(f"  {sysk.upper()}: mean dR2 {o.mean():+.4f} vs null {n.mean():+.4f}  "
              f"W={st:.1f} p={p:.3f}   mice p<0.05: {sum(r['p'] < 0.05 for r in rs)}/{len(rs)}")
    return out


def main():
    data = load_linked("keep", min_reaches=10)
    mice = sorted(data, key=int)
    rng = np.random.default_rng(1)
    res, summary = {}, []
    for m in mice:
        res[m] = {}
        for sysk in ("rnn", "mlp"):
            r = analyse_mouse(data[m], sysk, rng)
            res[m][sysk] = r
            d, nl = r["delta"], r["null"]
            # per-unit p against its own null, then a count of units that beat it
            thr = np.nanpercentile(nl, 95, axis=0)
            beat = float(np.mean(d > thr))
            summary.append(dict(mouse=m, system=sysk, n_units=r["n_units"],
                                n_reaches=r["n_reaches"],
                                r2_kin_med=float(np.nanmedian(r["r2_kin"])),
                                delta_med=float(np.nanmedian(d)),
                                null_med=float(np.nanmedian(nl)),
                                frac_units_beat_null95=beat))
            print(f"  M{m:<4} {sysk.upper():<4} units={r['n_units']:>3} "
                  f"R2kin={np.nanmedian(r['r2_kin']):+.3f}  "
                  f"dR2={np.nanmedian(d):+.4f}  null={np.nanmedian(nl):+.4f}  "
                  f"units>null95={beat*100:.0f}%")

    print("\naggregated across mice (per-mouse medians, Wilcoxon signed-rank):")
    agg = {}
    for sysk in ("rnn", "mlp"):
        o = np.array([np.nanmedian(res[m][sysk]["delta"]) for m in mice])
        n = np.array([np.nanmedian(res[m][sysk]["null"]) for m in mice])
        st, p = wilcoxon(o, n)
        agg[sysk] = dict(obs=o.tolist(), null=n.tolist(), stat=float(st), p=float(p),
                         mean_diff=float(np.mean(o - n)))
        print(f"  {sysk.upper()}: median dR2 {np.mean(o):+.4f} vs null {np.mean(n):+.4f}"
              f"   W={st:.1f}  p={p:.3f}  (n={len(mice)} mice)")

    pc_rows = run_pc_target(data, mice)

    figure(res, mice)
    json.dump({"summary": summary, "aggregate": agg, "pc_target": pc_rows,
               "per_unit": {m: {s: {"delta": res[m][s]["delta"].tolist(),
                                    "r2_kin": res[m][s]["r2_kin"].tolist(),
                                    "null_median": np.nanmedian(res[m][s]["null"], 0).tolist()}
                                for s in ("rnn", "mlp")} for m in mice}},
              open(HERE / "m1_link_encoding.json", "w"), indent=1)
    print("Wrote m1_link_encoding.json")


if __name__ == "__main__":
    main()
