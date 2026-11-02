"""
rotation_timecourse.py
======================
Rotation as a TIME COURSE rather than a scalar.

Every M1<->model comparison so far collapsed a reach to one number (how much it
rotates) and then asked whether those numbers covary. All of them are null. This
asks a different question: WHEN in the reach does each system rotate, and do M1
and the networks rotate at the same moments?

Per mouse and system:
  1  fit ONE plane for that mouse -- PCA on all its reaches concatenated (each
     reach unit-z-scored first), top 2 components. A fixed plane means the phase
     is comparable across reaches, which a per-reach plane does not give.
  2  project every reach into it, take the angle theta(t), unwrap it, and
     differentiate: omega(t), the instantaneous angular velocity, 49 points per
     reach. Also r(t), the distance from the plane's origin.
  3  the plane's orientation is arbitrary (PCA sign), so each system's plane is
     flipped, if needed, to make its median rotation direction positive. The
     fraction of reaches turning the dominant way is reported -- if that is near
     0.5 the system has no consistent direction and its profile means little.

Tests, all against M1 and also against the kinematics:
  profile   correlate the mean omega(t) profiles over the 49 timepoints
  per-reach correlate omega(t) reach by reach, then Stouffer over reaches
  frequency total unwrapped angle per reach (cycles), compared as distributions

THE NULL MATTERS MORE THAN USUAL. Two smooth curves locked to the same 50-step
window correlate for trivial reasons, so significance is judged against
CIRCULAR TIME SHIFTS of the model profile (all non-zero shifts), which preserves
the smoothness and the marginal distribution and destroys only the alignment.

Outputs:
    rotation_timecourse.json
    figures_mouse_ephys/rotation_timecourse_profiles.png
    figures_mouse_ephys/rotation_timecourse_summary.png

Run:  cd scripts/mouse_data && conda run -n myosuite python rotation_timecourse.py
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
from scipy.stats import pearsonr, norm

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                      # noqa: E402
from m1_link_common import OUT as FIGDIR, MCOL           # noqa: E402

ARCHS = [("rnn", "RNN", "#2b8cbe"), ("gru_linear", "GRUlin", "#4fa3d1"),
         ("pure_rnn", "pureRNN", "#8c6bb1"), ("mlp", "MLP", "#d1660d")]
REFS = [("m1", "M1"), ("kin", "kin")]
T = 50
MIN_REACHES = 3
OUT = HERE / "rotation_timecourse.json"


def plane_project(reaches):
    """
    reaches: list of (T,D). Unit-z-score each reach, concatenate, take the top 2
    PCs as ONE plane for the mouse, and project every reach into it.
    Returns (n_reach, T, 2), oriented so the median rotation is counter-clockwise.
    """
    Z = []
    for A in reaches:
        A = np.asarray(A, float)
        z = (A - A.mean(0)) / (A.std(0) + 1e-10)
        Z.append(z - z.mean(0))
    stack = np.concatenate(Z, 0)
    if stack.shape[1] < 2:
        return None, np.nan
    _, _, Vt = np.linalg.svd(stack - stack.mean(0), full_matrices=False)
    P = np.stack([z @ Vt[:2].T for z in Z])          # (n, T, 2)

    # orient: make the dominant rotation direction positive
    ang = np.unwrap(np.arctan2(P[..., 1], P[..., 0]), axis=1)
    net = ang[:, -1] - ang[:, 0]
    frac = float(np.mean(net > 0)) if len(net) else np.nan
    if np.median(net) < 0:
        P[..., 1] *= -1
        frac = 1 - frac
    return P, frac


def omega_r(P):
    """(n,T,2) -> omega (n,T-1) and r (n,T)."""
    ang = np.unwrap(np.arctan2(P[..., 1], P[..., 0]), axis=1)
    return np.diff(ang, axis=1), np.linalg.norm(P, axis=2)


def shift_null_p(a, b, obs):
    """p from all non-zero circular shifts of b against a."""
    n = len(b)
    rs = []
    for s in range(1, n):
        r = pearsonr(a, np.roll(b, s))[0]
        if np.isfinite(r):
            rs.append(abs(r))
    if not rs:
        return np.nan
    return float((np.sum(np.array(rs) >= abs(obs)) + 1) / (len(rs) + 1))


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")

    systems = [t for t, _, _ in ARCHS] + ["m1", "kin"]
    data, fracs = {}, {}
    for m in sorted(al, key=int):
        gids = sorted(g for g in v2.get(m, {})
                      if g in keep and g in al[m] and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        data[m], fracs[m] = {}, {}
        for sysk in systems:
            src, key = ((al[m], "m1_new") if sysk == "m1" else
                        (wk[m], "kin") if sysk == "kin" else (v2[m], sysk))
            P, frac = plane_project([src[g][key] for g in gids])
            if P is None:
                continue
            w, r = omega_r(P)
            data[m][sysk] = dict(omega=w, r=r)
            fracs[m][sysk] = frac
        print(f"   M{m:<5} {len(gids):>3} reaches   "
              + "  ".join(f"{s}:{fracs[m][s]:.2f}" for s in ("m1", "kin", "rnn")))
    mice = sorted(data, key=int)
    print(f"\n{len(mice)} mice · fraction after 'dominant direction' column above\n")

    out = {"mice": mice, "dominant_fraction": fracs, "profile": {}, "per_reach": {},
           "frequency": {}}

    for ref, rlab in REFS:
        print(f"{'='*78}\nMEAN omega(t) PROFILE vs {rlab} "
              f"(49 timepoints, circular-shift null)\n{'='*78}")
        print(f"  {'mouse':7s}" + "".join(f"{a:>18s}" for _, a, _ in ARCHS))
        for m in mice:
            if ref not in data[m]:
                continue
            a = data[m][ref]["omega"].mean(0)
            line = f"  M{m:<6}"
            for tag, alab, _ in ARCHS:
                b = data[m][tag]["omega"].mean(0)
                r = float(pearsonr(a, b)[0])
                p = shift_null_p(a, b, r)
                out["profile"][f"{ref}|{m}|{tag}"] = dict(r=r, p=p)
                line += f"{r:>+13.2f}{'*' if p < .05 else ' '}{p:>4.2f}"
            print(line)

        print(f"\n{'='*78}\nPER-REACH omega(t) vs {rlab} "
              f"(one r per reach, Stouffer over reaches)\n{'='*78}")
        print(f"  {'mouse':7s}{'n':>4}" + "".join(f"{a:>16s}" for _, a, _ in ARCHS))
        for m in mice:
            if ref not in data[m]:
                continue
            A = data[m][ref]["omega"]
            line = f"  M{m:<6}{A.shape[0]:>4}"
            for tag, alab, _ in ARCHS:
                B = data[m][tag]["omega"]
                rs = np.array([pearsonr(A[i], B[i])[0] for i in range(len(A))])
                rs = rs[np.isfinite(rs)]
                zs = np.arctanh(np.clip(rs, -.999, .999)) * np.sqrt(len(A[0]) - 3)
                Z = float(np.sum(zs) / np.sqrt(len(zs)))
                p = float(2 * norm.sf(abs(Z)))
                out["per_reach"][f"{ref}|{m}|{tag}"] = dict(
                    mean_r=float(rs.mean()), Z=Z, p=p, n=int(len(rs)))
                line += f"{rs.mean():>+11.2f}{'*' if p < .05 else ' '}"
            print(line)
        print()

    # rotation frequency: net unwrapped turns per reach
    print(f"{'='*78}\nROTATION per reach (net turns, mean +/- sd)\n{'='*78}")
    print(f"  {'mouse':7s}{'M1':>14s}{'kin':>14s}"
          + "".join(f"{a:>14s}" for _, a, _ in ARCHS))
    for m in mice:
        line = f"  M{m:<6}"
        for sysk in ["m1", "kin"] + [t for t, _, _ in ARCHS]:
            w = data[m][sysk]["omega"]
            turns = w.sum(1) / (2 * np.pi)
            out["frequency"][f"{m}|{sysk}"] = dict(
                mean=float(turns.mean()), sd=float(turns.std()))
            line += f"{turns.mean():>9.2f}±{turns.std():.2f}"
        print(line)

    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")
    pickle.dump(data, (HERE / "rotation_timecourse_data.pkl").open("wb"))
    print("wrote rotation_timecourse_data.pkl (profiles for the figures)")


if __name__ == "__main__":
    main()
