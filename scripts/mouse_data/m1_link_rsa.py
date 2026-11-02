"""
m1_link_rsa.py
==============
Representational similarity: do M1 and the models treat the SAME PAIRS of
reaches as similar?

The rotation-metric correlations ask whether one summary number covaries across
8 mice. RSA asks a sharper question inside each mouse, with the reach PAIR as
the unit of analysis (91 to 1891 pairs per mouse instead of 8 points):

    RDM_sys[i,j] = 1 - corr( pattern_i , pattern_j )        pattern = (50 x units)
    rho          = Spearman( RDM_M1 , RDM_model )  over the upper triangle

Both populations are driven by the same reach, so a positive raw rho is expected
and uninteresting on its own -- it can be entirely explained by the kinematics.
The reported effect is therefore the PARTIAL correlation, controlling the
kinematics RDM built from the same reaches:

    rho_partial = Spearman( RDM_M1 , RDM_model  |  RDM_kin )

Null: permute reach labels of the model RDM (rows and columns together) 2000x,
which preserves the RDM's internal structure and destroys only its alignment to
M1. Reported per mouse and combined across mice (Stouffer on the permutation z).

RNN vs MLP is carried through as the positive control: two populations that are
genuinely different functions of the same input and should agree strongly.

Outputs (figures_mouse_ephys/):
    m1_link_rsa.png/.svg       per-mouse nulls + summary
    m1_link_rsa.json           every rho, partial rho, p and z

Run:  cd scripts/mouse_data && <myosuite python> m1_link_rsa.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, norm

from m1_link_common import load_linked, OUT, MCOL, C_RNN, C_MLP

HERE = Path(__file__).parent
N_PERM = 2000
PAIRS = [("m1", "rnn", "M1 vs RNN", C_RNN),
         ("m1", "mlp", "M1 vs MLP", C_MLP),
         ("rnn", "mlp", "RNN vs MLP", "#2ca02c")]


def rdm(X):
    """X (R,T,D) -> (R,R) correlation-distance matrix over flattened patterns."""
    P = X.reshape(X.shape[0], -1)
    P = P - P.mean(1, keepdims=True)
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    return 1.0 - P @ P.T


def upper(M):
    iu = np.triu_indices(M.shape[0], 1)
    return M[iu]


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def partial_spearman(a, b, c):
    """Spearman(a,b) with the rank-linear contribution of c removed from both."""
    ra, rb, rc = (rankdata(x).astype(float) for x in (a, b, c))
    for v in (ra, rb, rc):
        v -= v.mean()
    rc_n = rc / (np.linalg.norm(rc) + 1e-12)
    ra_r = ra - (ra @ rc_n) * rc_n
    rb_r = rb - (rb @ rc_n) * rc_n
    return float(ra_r @ rb_r / (np.linalg.norm(ra_r) * np.linalg.norm(rb_r) + 1e-12))


def perm_null(Ma, Mb, Mc, rng, partial):
    """Permute reach labels of Mb; recompute (partial) rho against Ma."""
    a, c = upper(Ma), upper(Mc)
    out = np.empty(N_PERM)
    R = Mb.shape[0]
    for i in range(N_PERM):
        p = rng.permutation(R)
        b = upper(Mb[np.ix_(p, p)])
        out[i] = partial_spearman(a, b, c) if partial else spearman(a, b)
    return out


def main():
    data = load_linked("keep", min_reaches=8)
    mice = sorted(data, key=int)
    rng = np.random.default_rng(0)
    res, rows = {}, []

    for m in mice:
        d = data[m]
        R = {k: rdm(d[k]) for k in ("m1", "rnn", "mlp", "kin")}
        res[m] = {}
        print(f"\nM{m}  ({len(d['gids'])} reaches, {len(upper(R['m1']))} reach pairs)")
        for xk, yk, lab, _ in PAIRS:
            a, b, c = upper(R[xk]), upper(R[yk]), upper(R["kin"])
            raw = spearman(a, b)
            par = partial_spearman(a, b, c)
            null_raw = perm_null(R[xk], R[yk], R["kin"], rng, partial=False)
            null_par = perm_null(R[xk], R[yk], R["kin"], rng, partial=True)
            z = (par - null_par.mean()) / (null_par.std() + 1e-12)
            p = float((np.sum(null_par >= par) + 1) / (N_PERM + 1))
            res[m][lab] = dict(raw=raw, partial=par, null_raw=null_raw,
                               null_partial=null_par, z=float(z), p=p,
                               n_pairs=int(len(a)))
            rows.append(dict(mouse=m, pair=lab, n_pairs=int(len(a)), rho_raw=raw,
                             rho_partial=par, z=float(z), p=p,
                             rho_kin_m1=spearman(a, c) if xk == "m1" else None))
            print(f"   {lab:<12} rho={raw:+.3f}  partial={par:+.3f}  "
                  f"z={z:+5.2f}  p={p:.4f}")

    # combined across mice (Stouffer on the permutation z)
    print(f"\ncombined across {len(mice)} mice (Stouffer):")
    comb = {}
    for _, _, lab, _ in PAIRS:
        zs = np.array([res[m][lab]["z"] for m in mice])
        Z = float(zs.sum() / np.sqrt(len(zs)))
        pc = float(norm.sf(Z))
        pars = np.array([res[m][lab]["partial"] for m in mice])
        comb[lab] = dict(Z=Z, p=pc, mean_partial=float(pars.mean()),
                         mice_sig=int(sum(res[m][lab]["p"] < 0.05 for m in mice)))
        print(f"   {lab:<12} mean partial rho={pars.mean():+.3f}  "
              f"Stouffer Z={Z:+.2f}  p={pc:.2e}  mice p<0.05: "
              f"{comb[lab]['mice_sig']}/{len(mice)}")

    figure(res, comb, mice)
    json.dump({"rows": rows, "combined": comb}, open(HERE / "m1_link_rsa.json", "w"), indent=1)
    print("\nWrote m1_link_rsa.json")


def figure(res, comb, mice):
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(3, len(mice) + 1, width_ratios=[1] * len(mice) + [1.35],
                          hspace=.55, wspace=.35)
    for r, (_, _, lab, col) in enumerate(PAIRS):
        for c, m in enumerate(mice):
            ax = fig.add_subplot(gs[r, c])
            d = res[m][lab]
            ax.hist(d["null_partial"], bins=40, color="0.8", zorder=2)
            ax.axvline(d["partial"], color=col, lw=2, zorder=3)
            ax.set_title(f"M{m}  z={d['z']:+.1f}", fontsize=8,
                         color=col if d["p"] < 0.05 else "0.4",
                         fontweight="bold" if d["p"] < 0.05 else "normal")
            ax.set_yticks([]); ax.tick_params(labelsize=6)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if c == 0:
                ax.set_ylabel(lab, fontsize=9, color=col)
            if r == len(PAIRS) - 1:
                ax.set_xlabel("partial ρ", fontsize=7)
        # summary column: raw vs partial per mouse
        ax = fig.add_subplot(gs[r, len(mice)])
        for i, m in enumerate(mice):
            d = res[m][lab]
            ax.plot([0, 1], [d["raw"], d["partial"]], color=MCOL[m], lw=1.2, zorder=2)
            ax.scatter([0], [d["raw"]], s=18, color=MCOL[m], zorder=3)
            ax.scatter([1], [d["partial"]], s=40, color=MCOL[m], zorder=3,
                       edgecolor="white", linewidth=.5)
            ax.annotate(f"M{m}", (1, d["partial"]), xytext=(4, 0), fontsize=6.5,
                        textcoords="offset points", color=MCOL[m], va="center")
        ax.axhline(0, color="black", lw=.8, ls="--")
        ax.set_xlim(-.25, 1.5); ax.set_xticks([0, 1])
        ax.set_xticklabels(["raw", "partial\n(kin removed)"], fontsize=7)
        ax.set_ylabel("Spearman ρ", fontsize=8)
        ax.set_title(f"Stouffer Z={comb[lab]['Z']:+.1f}, p={comb[lab]['p']:.1e}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.2, ls="--")
    fig.suptitle("Representational similarity — do M1 and the models organise the same reaches alike?\n"
                 "one point per reach PAIR · grey = label-shuffle null · "
                 "partial ρ removes the kinematics RDM · good reaches", fontsize=12, y=.98)
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"m1_link_rsa.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved m1_link_rsa.png/.svg")


if __name__ == "__main__":
    main()
