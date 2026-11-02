"""
m1_rotation_controls.py
=======================
Two controls on the finding that M1 has no consistent single-reach rotation
direction (0.56-0.83 of reaches turning the dominant way, against 0.96-1.00 for
every network).

That could mean either of two very different things, and the trajectory picture
cannot separate them:

  A  M1 genuinely lacks consistent single-reach rotation here -- plausible, since
     these are single-direction reaches and classical rotational dynamics were
     reported on trial-AVERAGED, multi-condition data.
  B  single-trial M1 is simply too noisy. Spike counts from tens of neurons over
     a third of a second are far noisier than a network's hidden state, and noise
     scrambles the measured direction.

CONTROL 1 -- TRIAL AVERAGE. Average each mouse's reaches (z-scored per unit
within reach, so the average is not dominated by high-rate units), then look for
rotation in the average. If the average rotates cleanly while single reaches do
not, the single-reach scrambling is noise (B). If the average does not rotate
either, M1 really has no consistent rotation in this dataset (A).
Split-half reliability accompanies it: average two random halves of the reaches
and correlate the resulting trajectories. High reliability means the average is
signal rather than a smoothed accident.

CONTROL 2 -- RECORDING QUALITY. Does a mouse's direction consistency track its
unit count, its median firing rate (df_neural.json overall_rate), its dead-unit
fraction or its reach count? If the well-recorded mice are the consistent ones,
that points at B. n=8, so this is descriptive.

Outputs:
    m1_rotation_controls.json
    figures_mouse_ephys/m1_rotation_controls.png

Run:  cd scripts/mouse_data && conda run -n myosuite python m1_rotation_controls.py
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
from scipy.stats import spearmanr, pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_timecourse import ARCHS, MIN_REACHES        # noqa: E402
from reach_quality import keep_gids                       # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL            # noqa: E402

SYS = ["m1", "kin"] + [t for t, _, _ in ARCHS]
LAB = {"m1": "M1", "kin": "kin", **{t: l for t, l, _ in ARCHS}}
COL = {"m1": "#111111", "kin": "#888888", **{t: c for t, _, c in ARCHS}}
NSPLIT = 200
OUT = HERE / "m1_rotation_controls.json"


def zscored(A):
    A = np.asarray(A, float)
    z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    return z - z.mean(0)


def turns_of(traj):
    """Net turns of a (T,2) trajectory about the origin."""
    ang = np.unwrap(np.arctan2(traj[:, 1], traj[:, 0]))
    return float((ang[-1] - ang[0]) / (2 * np.pi))


def project(X, basis):
    return X @ basis.T


def plane_of(X):
    """Top-2 PC basis of a (T,D) trajectory."""
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return Vt[:2]


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    tc = json.load(open(HERE / "rotation_timecourse.json"))
    rng = np.random.default_rng(0)

    # ---- per-unit firing rates -------------------------------------------
    dn = json.load(open(HERE / "df_neural.json"))
    rates = {}
    for k, mouse in dn["mouse"].items():
        rates.setdefault(str(mouse), []).append(float(dn["overall_rate"][k]))

    out = {"average": {}, "splithalf": {}, "quality": {}}
    avg_traj = {}
    print(f"{'mouse':7s}{'sys':9s}{'avg turns':>11}{'single |turns| med':>20}"
          f"{'split-half r':>14}")
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {})
                      if g in keep and g in al[m] and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        avg_traj[m] = {}
        for sysk in SYS:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            Z = np.stack([zscored(src[g][key]) for g in gids])      # (n,T,D)
            mean_X = Z.mean(0)
            B = plane_of(mean_X)
            P = project(mean_X, B)
            t_avg = turns_of(P)
            if t_avg < 0:                       # orient for display
                B[1] *= -1
                P = project(mean_X, B)
                t_avg = turns_of(P)
            avg_traj[m][sysk] = P

            # single-reach turns in the SAME plane
            singles = np.array([turns_of(project(Z[i], B)) for i in range(len(Z))])

            # split-half reliability of the average trajectory
            rs = []
            for _ in range(NSPLIT):
                idx = rng.permutation(len(Z))
                h1, h2 = idx[: len(Z) // 2], idx[len(Z) // 2:]
                if len(h1) < 2 or len(h2) < 2:
                    break
                a = project(Z[h1].mean(0), B).ravel()
                b = project(Z[h2].mean(0), B).ravel()
                rs.append(pearsonr(a, b)[0])
            rel = float(np.mean(rs)) if rs else np.nan

            out["average"][f"{m}|{sysk}"] = dict(
                turns=t_avg, single_med_abs=float(np.median(np.abs(singles))),
                single_med=float(np.median(singles)),
                frac_same=float(np.mean(singles > 0)))
            out["splithalf"][f"{m}|{sysk}"] = rel
            if sysk in ("m1", "rnn", "mlp"):
                print(f"M{m:<6}{LAB[sysk]:9s}{t_avg:>11.2f}"
                      f"{np.median(np.abs(singles)):>20.2f}{rel:>14.2f}")

        r = rates.get(m, [])
        D = np.asarray(al[m][gids[0]]["m1_new"], float)
        dead = float(np.mean(D.std(0) < 1e-9))
        out["quality"][m] = dict(
            n_units=int(D.shape[1]), n_reaches=len(gids),
            median_rate=float(np.median(r)) if r else None,
            n_units_meta=len(r), dead_frac=dead,
            consistency=float(tc["dominant_fraction"][m]["m1"]))
        print()

    # ---- control 2: consistency vs recording quality ----------------------
    mice = sorted(out["quality"], key=int)
    print(f"\n{'='*76}\nCONTROL 2 — does M1 direction consistency track recording "
          f"quality?\n{'='*76}")
    print(f"{'mouse':7s}{'consistency':>13}{'units':>7}{'med rate':>10}"
          f"{'dead frac':>11}{'reaches':>9}")
    for m in mice:
        q = out["quality"][m]
        print(f"M{m:<6}{q['consistency']:>13.2f}{q['n_units']:>7}"
              f"{(q['median_rate'] or np.nan):>10.2f}{q['dead_frac']:>11.2f}"
              f"{q['n_reaches']:>9}")
    cons = np.array([out["quality"][m]["consistency"] for m in mice])
    for field in ("n_units", "median_rate", "dead_frac", "n_reaches"):
        v = np.array([out["quality"][m][field] if out["quality"][m][field] is not None
                      else np.nan for m in mice], float)
        ok = np.isfinite(v) & np.isfinite(cons)
        rho, p = spearmanr(v[ok], cons[ok])
        out["quality_corr"] = out.get("quality_corr", {})
        out["quality_corr"][field] = dict(rho=float(rho), p=float(p), n=int(ok.sum()))
        print(f"   consistency vs {field:<12} rho={rho:+.2f}  p={p:.3f}  n={ok.sum()}")

    figure(avg_traj, out, mice)
    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


def figure(avg_traj, out, mice):
    fig = plt.figure(figsize=(19, 9.5))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1])

    # (a) averaged trajectories, M1 vs RNN vs MLP, one panel per mouse
    for i, m in enumerate(mice):
        ax = fig.add_subplot(gs[0, i % 5]) if i < 5 else None
        if ax is None:
            continue
        for sysk in ("m1", "rnn", "mlp", "kin"):
            P = avg_traj[m][sysk]
            P = P / (np.abs(P).max() + 1e-12)
            ax.plot(P[:, 0], P[:, 1], "-", color=COL[sysk], lw=2.2 if sysk == "m1" else 1.3,
                    alpha=.95 if sysk == "m1" else .8,
                    ls="--" if sysk == "kin" else "-",
                    label=LAB[sysk] if i == 0 else None, zorder=5 if sysk == "m1" else 3)
            ax.plot(P[0, 0], P[0, 1], "o", ms=5, color=COL[sysk], zorder=6)
        t = out["average"][f"{m}|m1"]["turns"]
        rel = out["splithalf"][f"{m}|m1"]
        ax.set_title(f"M{m}\nM1 avg turns={t:+.2f} · split-half r={rel:.2f}",
                     fontsize=9.5)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.axhline(0, color="#eee", lw=.6); ax.axvline(0, color="#eee", lw=.6)
        if i == 0:
            ax.legend(fontsize=8, frameon=False)

    # (b) averaged vs single-reach turns
    ax = fig.add_subplot(gs[1, 0:2])
    for si, sysk in enumerate(SYS):
        a = [out["average"][f"{m}|{sysk}"]["turns"] for m in mice]
        s = [out["average"][f"{m}|{sysk}"]["single_med"] for m in mice]
        ax.scatter([si - .16] * len(a), a, s=55, color=COL[sysk], lw=0, zorder=3)
        ax.scatter([si + .16] * len(s), s, s=55, facecolor="none",
                   edgecolor=COL[sysk], lw=1.2, zorder=3)
    ax.axhline(0, color="#3a4149", lw=1.1)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9.5)
    ax.set_ylabel("net turns per reach", fontsize=9.5)
    ax.set_title("filled = trial-AVERAGED trajectory · open = median single reach\n"
                 "if averaging rescued M1, its filled points would sit far above "
                 "its open ones", fontsize=10)

    # (c) split-half reliability
    ax = fig.add_subplot(gs[1, 2])
    for si, sysk in enumerate(SYS):
        v = [out["splithalf"][f"{m}|{sysk}"] for m in mice]
        ax.scatter([si] * len(v), v, s=55, color=COL[sysk], lw=0, zorder=3)
        ax.plot([si - .3, si + .3], [np.median(v)] * 2, color="#111", lw=2.2, zorder=5)
    ax.set_xticks(range(len(SYS)))
    ax.set_xticklabels([LAB[s] for s in SYS], fontsize=9, rotation=45)
    ax.set_ylim(-.2, 1.05)
    ax.set_ylabel("split-half r of the average", fontsize=9.5)
    ax.set_title("is the average signal?", fontsize=10)

    # (d,e) consistency vs quality
    for k, field, lab in ((3, "n_units", "M1 units recorded"),
                          (4, "median_rate", "median firing rate (Hz)")):
        ax = fig.add_subplot(gs[1, k])
        for m in mice:
            q = out["quality"][m]
            if q[field] is None:
                continue
            ax.scatter(q[field], q["consistency"], s=90, color=MCOL[m], lw=0, zorder=3)
            ax.annotate(f"M{m}", (q[field], q["consistency"]), fontsize=7.5,
                        xytext=(0, 8), textcoords="offset points", ha="center")
        c = out["quality_corr"][field]
        ax.axhline(.5, color="#c0392b", lw=1, ls="--")
        ax.set_xlabel(lab, fontsize=9)
        ax.set_ylabel("M1 direction consistency", fontsize=9)
        ax.set_title(f"rho={c['rho']:+.2f}, p={c['p']:.2f}", fontsize=10)

    for ax in fig.get_axes():
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.18, ls="--")
    fig.suptitle("Is M1's scrambled single-reach rotation real, or just noise?\n"
                 "top: trial-averaged trajectories (first five mice) · "
                 "bottom: averaged vs single-reach rotation, reliability of the "
                 "average, and whether consistency tracks recording quality",
                 fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"m1_rotation_controls.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved m1_rotation_controls.png/.svg")


if __name__ == "__main__":
    main()
