"""
m1_link_phase.py
================
Population COMPOSITION of the rotation, as distributions over units.

Every previous comparison asks how strongly a population rotates. This one asks
how the rotation is built: each unit has a loading on the jPC1-jPC2 rotational
plane, which gives it a phase (where in the cycle it peaks) and a magnitude (how
much it contributes). Two populations can have identical rotation scores and
completely different composition -- e.g. rotation carried by a handful of units
with clustered phases, versus spread evenly around the circle.

    W        = pca.components_.T @ jpcs        (units x 2), analysis space
    phase_u  = atan2(W[u,1], W[u,0])
    mag_u    = ||W[u,:]||  , reported as a share of the population total

n = 862 M1 units and 768 hidden units per architecture, pooled across 6 mice --
two to three orders of magnitude more data points than the 8-mouse scatter.

Handling the arbitrary basis
----------------------------
The jPC plane is defined up to a rotation and a reflection, so absolute phase is
meaningless. Two things fix this:
  * Reflection: each population's plane is flipped, if needed, so that the mean
    angular velocity of its trajectories is positive -- all populations then
    rotate the same way and phase ORDER is comparable.
  * Rotation: Kuiper's two-sample test is invariant to the choice of origin on
    the circle, so it can be applied to the raw phases. For plotting only, each
    mouse's phases are rotated to put their circular mean at zero.

Rotation-invariant summaries reported alongside: resultant length R (0 = phases
spread evenly around the cycle, 1 = all units in phase) and the participation
ratio of the loading magnitudes (how many units effectively carry the plane).

Outputs (figures_mouse_ephys/):
    m1_link_phase.png/.svg     rose plots, magnitude distributions, summaries
    m1_link_phase.json         per-unit phases and magnitudes, tests

Run:  cd scripts/mouse_data && <myosuite python> m1_link_phase.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import jPCA

from arch_rotation_corr import TIMES
from m1_link_common import load_linked, OUT, MCOL, C_SYS

HERE = Path(__file__).parent
SYSKEYS = ("m1", "rnn", "mlp")
NUM_PCS, SOFTNORM = 6, 5.0
N_PERM = 2000
RNG = np.random.default_rng(0)


# ── the jPCA pipeline, with the PCA basis kept so loadings map back to units ──
def plane_loadings(datas):
    """
    datas: list of (T,N) condition trajectories.
    Returns (W (N,2), phases (N,), mags (N,), mean_omega) replicating
    jPCA.util.preprocess exactly (soft-normalise, subtract cross-condition mean,
    PCA to 6) and then fitting jPCA in that PC space.
    """
    X = np.stack(datas, 0).astype(float)                       # (C,T,N)
    rng_ = X.max(axis=(0, 1)) - X.min(axis=(0, 1))
    X = X / (rng_ + SOFTNORM)
    X = X - X.mean(0, keepdims=True)
    C, T, N = X.shape
    if N < NUM_PCS or C < 3:
        return None

    flat = np.concatenate(X)
    pca = PCA(NUM_PCS).fit(flat)
    P = pca.transform(flat).reshape(C, T, NUM_PCS)

    m = jPCA.JPCA(num_jpcs=2)
    proj, _, _, _ = m.fit([p.copy() for p in P], times=list(TIMES),
                          tstart=float(TIMES[0]), tend=float(TIMES[-1]),
                          pca=False, subtract_cc_mean=False, soft_normalize=-1)
    jpcs = np.asarray(m.jpcs)                                   # (6,2)

    # rotation direction of the population, so every plane spins the same way
    om = []
    for p in proj:
        th = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
        om.append(np.diff(th))
    mean_om = float(np.mean(np.concatenate(om)))
    if mean_om < 0:                       # reflect: flip the 2nd plane axis
        jpcs = jpcs * np.array([1.0, -1.0])
        mean_om = -mean_om

    W = pca.components_.T @ jpcs                                # (N,2)
    ph = np.arctan2(W[:, 1], W[:, 0])
    mg = np.hypot(W[:, 0], W[:, 1])
    return W, ph, mg, mean_om


# ── circular statistics ──────────────────────────────────────────────────────
def resultant(ph, w=None):
    w = np.ones_like(ph) if w is None else w
    return float(np.abs(np.sum(w * np.exp(1j * ph))) / np.sum(w))


def circ_mean(ph):
    return float(np.angle(np.sum(np.exp(1j * ph))))


def participation_ratio(mg):
    """Effective number of units carrying the plane: (sum m^2)^2 / sum m^4."""
    m2 = mg ** 2
    return float(m2.sum() ** 2 / (np.sum(m2 ** 2) + 1e-30))


def kuiper_2samp(a, b):
    """
    Kuiper's V for two circular samples -- invariant to where the circle is cut,
    which is exactly what an arbitrary jPC basis requires. p by label permutation.
    """
    def V(x, y):
        allv = np.sort(np.concatenate([x, y]))
        fx = np.searchsorted(np.sort(x), allv, "right") / len(x)
        fy = np.searchsorted(np.sort(y), allv, "right") / len(y)
        d = fx - fy
        return float(d.max() - d.min())

    obs = V(a, b)
    pool = np.concatenate([a, b])
    n = len(a)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        p = RNG.permutation(pool)
        null[i] = V(p[:n], p[n:])
    return obs, float((np.sum(null >= obs) + 1) / (N_PERM + 1)), null


def zscore_per_reach(A):
    """(R,T,D) -> each unit z-scored over time within each reach, i.e. exactly
    the preprocessing M1 already carries (rotation_m1_rebuilt._zscore)."""
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-10)


def run_variant(data, mice, match_z):
    """match_z=True applies M1's per-reach z-scoring to the hidden states too,
    so no phase difference can come from the two sides being scaled differently."""
    per = {s: {"phase": [], "mag": [], "mouse": []} for s in SYSKEYS}
    rows = []
    for m in mice:
        d = data[m]
        for s in SYSKEYS:
            arr = d["m1"] if s == "m1" else d[s]
            if match_z and s != "m1":
                arr = zscore_per_reach(arr)
            res = plane_loadings([arr[i] for i in range(arr.shape[0])])
            if res is None:
                print(f"  M{m} {s}: skipped"); continue
            W, ph, mg, om = res
            mg_share = mg / (mg.sum() + 1e-30)
            per[s]["phase"].append(ph)
            per[s]["mag"].append(mg_share)
            per[s]["mouse"].append(np.full(len(ph), m))
            rows.append(dict(mouse=m, system=s, n_units=int(len(ph)),
                             resultant=resultant(ph), resultant_w=resultant(ph, mg),
                             pr=participation_ratio(mg),
                             pr_frac=participation_ratio(mg) / len(mg),
                             mean_omega=om))
            print(f"  M{m:<4} {s.upper():<4} units={len(ph):>3}  R={resultant(ph):.3f}  "
                  f"R_w={resultant(ph, mg):.3f}  PR={participation_ratio(mg):5.1f} "
                  f"({participation_ratio(mg)/len(mg)*100:.0f}% of units)  "
                  f"omega={om:+.4f}")

    for s in SYSKEYS:
        for k in ("phase", "mag", "mouse"):
            per[s][k] = np.concatenate(per[s][k])
    return per, rows


def main():
    data = load_linked("keep", min_reaches=8)
    mice = sorted(data, key=int)

    print("\n--- control: hidden states z-scored per reach, exactly like M1 ---")
    per_z, rows_z = run_variant(data, mice, match_z=True)
    ctrl = []
    for s in ("rnn", "mlp"):
        V, p, _ = kuiper_2samp(per_z["m1"]["phase"], per_z[s]["phase"])
        rs = [r for r in rows_z if r["system"] == s]
        ctrl.append(dict(pair=f"M1-{s.upper()}", V=V, p=p,
                         R=float(np.mean([r["resultant"] for r in rs]))))
        print(f"   M1 vs {s.upper():<4} V={V:.3f} p={p:.4f}  "
              f"R={np.mean([r['resultant'] for r in rs]):.3f}")
    rm1 = [r for r in rows_z if r["system"] == "m1"]
    print(f"   M1 R={np.mean([r['resultant'] for r in rm1]):.3f}")

    print("\n--- main analysis: each system as the rest of the pipeline uses it ---")
    per, rows = run_variant(data, mice, match_z=False)

    print("\nphase-distribution shape — Kuiper two-sample vs M1 "
          "(origin-invariant, so the arbitrary jPC basis does not matter):")
    tests = []
    for s in ("rnn", "mlp"):
        V, p, _ = kuiper_2samp(per["m1"]["phase"], per[s]["phase"])
        tests.append(dict(pair=f"M1-{s.upper()}", V=V, p=p,
                          n_a=int(len(per["m1"]["phase"])), n_b=int(len(per[s]["phase"]))))
        print(f"   M1 vs {s.upper():<4} V={V:.3f}  p={p:.4f}  "
              f"(n={len(per['m1']['phase'])} vs {len(per[s]['phase'])})")
    V, p, _ = kuiper_2samp(per["rnn"]["phase"], per["mlp"]["phase"])
    tests.append(dict(pair="RNN-MLP", V=V, p=p, n_a=int(len(per["rnn"]["phase"])),
                      n_b=int(len(per["mlp"]["phase"]))))
    print(f"   RNN vs MLP V={V:.3f}  p={p:.4f}")

    print("\nconcentration and spread (rotation-invariant):")
    print(f"{'system':<8}{'units':>7}{'R (uniform=0)':>15}{'R weighted':>12}"
          f"{'PR':>8}{'PR/units':>10}")
    for s in SYSKEYS:
        rs = [r for r in rows if r["system"] == s]
        print(f"{s.upper():<8}{len(per[s]['phase']):>7}"
              f"{np.mean([r['resultant'] for r in rs]):>15.3f}"
              f"{np.mean([r['resultant_w'] for r in rs]):>12.3f}"
              f"{np.mean([r['pr'] for r in rs]):>8.1f}"
              f"{np.mean([r['pr_frac'] for r in rs]):>10.2f}")

    figure(per, rows, mice, tests)
    json.dump({"per_mouse": rows, "tests": tests, "zscore_control": ctrl,
               "units": {s: {"phase": per[s]["phase"].tolist(),
                             "mag": per[s]["mag"].tolist(),
                             "mouse": per[s]["mouse"].tolist()} for s in SYSKEYS}},
              open(HERE / "m1_link_phase.json", "w"), indent=1)
    print("\nWrote m1_link_phase.json")


def figure(per, rows, mice, tests):
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=.35, wspace=.3)

    # row 1: rose plots, per-mouse circular mean removed for display
    for j, s in enumerate(SYSKEYS):
        ax = fig.add_subplot(gs[0, j], projection="polar")
        ph = per[s]["phase"].copy()
        for m in np.unique(per[s]["mouse"]):
            sel = per[s]["mouse"] == m
            ph[sel] = np.angle(np.exp(1j * (ph[sel] - circ_mean(ph[sel]))))
        bins = np.linspace(-np.pi, np.pi, 25)
        h, _ = np.histogram(ph, bins=bins)
        ax.bar(bins[:-1] + np.diff(bins) / 2, h / h.sum(), width=np.diff(bins),
               color=C_SYS[s], alpha=.85, edgecolor="white", linewidth=.5)
        rs = [r for r in rows if r["system"] == s]
        ax.set_title(f"{s.upper()} — {len(ph)} units\nR={np.mean([r['resultant'] for r in rs]):.3f} "
                     f"(0 = evenly spread)", fontsize=10, pad=16)
        ax.set_yticklabels([]); ax.tick_params(labelsize=7)

    # row 2 left: magnitude distributions
    ax = fig.add_subplot(gs[1, 0])
    for s in SYSKEYS:
        v = np.sort(per[s]["mag"])[::-1]
        ax.plot(np.arange(1, len(v) + 1) / len(v), np.cumsum(v), color=C_SYS[s],
                lw=2, label=s.upper())
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfectly even")
    ax.set_xlabel("fraction of units, ranked by plane loading", fontsize=9)
    ax.set_ylabel("cumulative share of the plane", fontsize=9)
    ax.set_title("Is the rotation carried by a few units or all of them?", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)

    # row 2 middle: per-mouse resultant
    ax = fig.add_subplot(gs[1, 1])
    for j, s in enumerate(SYSKEYS):
        for m in mice:
            r = next((x for x in rows if x["mouse"] == m and x["system"] == s), None)
            if r:
                ax.scatter([j], [r["resultant"]], s=40, color=MCOL[m], zorder=3,
                           edgecolor="white", linewidth=.5)
                ax.annotate(f"M{m}", (j, r["resultant"]), xytext=(5, 0), fontsize=6.5,
                            textcoords="offset points", color=MCOL[m], va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([s.upper() for s in SYSKEYS], fontsize=9)
    ax.set_ylabel("phase concentration R", fontsize=9)
    ax.set_title("phase clustering per mouse\n(higher = units peak together)", fontsize=9.5)

    # row 2 right: participation ratio
    ax = fig.add_subplot(gs[1, 2])
    for j, s in enumerate(SYSKEYS):
        for m in mice:
            r = next((x for x in rows if x["mouse"] == m and x["system"] == s), None)
            if r:
                ax.scatter([j], [r["pr_frac"] * 100], s=40, color=MCOL[m], zorder=3,
                           edgecolor="white", linewidth=.5)
                ax.annotate(f"M{m}", (j, r["pr_frac"] * 100), xytext=(5, 0), fontsize=6.5,
                            textcoords="offset points", color=MCOL[m], va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([s.upper() for s in SYSKEYS], fontsize=9)
    ax.set_ylabel("effective units carrying the plane (%)", fontsize=9)
    ax.set_title("participation ratio / population size", fontsize=9.5)

    for ax in fig.get_axes():
        if ax.name != "polar":
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.2, ls="--")
    tl = " · ".join(f"{t['pair']} Kuiper V={t['V']:.2f} p={t['p']:.3f}" for t in tests)
    fig.suptitle("How the rotation is built, unit by unit — phase and loading on the jPC1–jPC2 plane\n"
                 + tl, fontsize=11.5)
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"m1_link_phase.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved m1_link_phase.png/.svg")


if __name__ == "__main__":
    main()
