"""
tangling_dim_control.py
=======================
Control for the one comparison that survives the window fix: M1 is less tangled
than both trained policies in 8/8 mice (model window). Is that geometry, or an
artifact of the three populations having different dimensionality and scale?

Dimensionality is in fact ALREADY matched -- rotation_metrics.analyse_data runs
`_jpca_preprocess(..., pca=True, num_pcs=6)` before `_tangling`, so every system
is reduced to the same 6 PCs regardless of unit count. This script verifies that
empirically and then tests the two things that are NOT controlled:

    scale  tangling = max ||dv||^2 / (||dx||^2 + alpha*Var(X)); the numerator
           carries 1/dt^2 and the denominator does not, so a system whose 6 PCs
           hold more variance is not on the same footing. Re-run with each
           system's processed trajectories rescaled to unit total variance.
    k      re-run the whole comparison at num_pcs = 3, 6, 9, 12.

Everything else is held to the existing pipeline: same best-8 reach selection,
same jPCA preprocessing, same tangling function, same reach set.

Run:  cd scripts/mouse_data && conda run -n myosuite python tangling_dim_control.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import rotation_metrics as RM                       # noqa: E402
from rotation_metrics import _jpca_preprocess, _select_best, _snap, _tangling  # noqa: E402
from arch_rotation_corr import TIMES                # noqa: E402
from reach_quality import keep_gids                 # noqa: E402

SYSTEMS = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP")]
TRAJ = HERE / "traj_by_mouse_aligned.pkl"           # M1 on the model window
KS = (3, 6, 9, 12)
OUT = HERE / "tangling_dim_control.json"


def tangling_for(dbc, times, num_pcs, unit_variance):
    """analyse_data's tangling path, with num_pcs and scaling exposed."""
    best = _select_best(dbc, times)
    sel = [dbc[k] for k in best]
    D = sel[0].shape[1]
    k = min(num_pcs, D)
    if (min(RM.NUM_JPCS, D, len(sel) - 1) // 2) * 2 < 2:
        return None, None, None
    tl = list(times)
    ts, te = _snap(RM.TSTART, tl), _snap(RM.TEND, tl)

    processed, _, _ = _jpca_preprocess(sel, tl, tstart=ts, tend=te,
                                       pca=True, num_pcs=k,
                                       subtract_cc_mean=True)
    dim = processed[0].shape[1]
    var = float(np.sum(np.var(np.concatenate(processed, 0), axis=0)))
    if unit_variance:
        if var <= 0:
            return None, dim, var
        processed = [p / np.sqrt(var) for p in processed]

    win = np.asarray(tl)
    win = win[(win >= ts) & (win <= te)]
    dt = float(np.mean(np.diff(win))) if len(win) >= 2 else 0.02
    return _tangling(processed, dt), dim, var


def main():
    if not TRAJ.exists():
        raise SystemExit(f"{TRAJ.name} missing - run m1_alignment_fix.py first")
    traj = pickle.load(open(TRAJ, "rb"))
    keep = set(keep_gids())

    results = {}
    for scaling in ("raw", "unit-variance"):
        for k in KS:
            rows = []
            for m in sorted(traj, key=lambda x: int(x)):
                gids = [g for g in traj[m] if g in keep]
                if len(gids) < 3:
                    continue
                rec = {"mouse": m, "n_reaches": len(gids)}
                for sysk, _ in SYSTEMS:
                    dbc = {i: traj[m][g][sysk] for i, g in enumerate(gids)}
                    t, dim, var = tangling_for(dbc, TIMES, k,
                                               scaling == "unit-variance")
                    rec[sysk] = t
                    rec[f"{sysk}_dim"] = dim
                    rec[f"{sysk}_var"] = var
                rows.append(rec)
            results[f"{scaling}|k={k}"] = rows

    # ---- report -----------------------------------------------------------
    print("Dimensionality actually used (should be identical across systems):")
    r0 = results[f"raw|k={KS[1]}"][0]
    print("   k=6 ->", {lab: r0[f"{s}_dim"] for s, lab in SYSTEMS},
          " unit counts differ upstream, PCs do not")

    for key, rows in results.items():
        scaling, kk = key.split("|")
        n = len(rows)
        wins_rnn = sum(1 for r in rows if r["m1_new"] < r["rnn"])
        wins_mlp = sum(1 for r in rows if r["m1_new"] < r["mlp"])
        med_rnn = float(np.median([r["rnn"] / r["m1_new"] for r in rows]))
        med_mlp = float(np.median([r["mlp"] / r["m1_new"] for r in rows]))
        # two-sided sign test against p=0.5
        from math import comb
        def sign_p(w):
            tail = sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n
            return min(1.0, 2 * tail)
        print(f"\n{scaling:13s} {kk:6s} (n={n} mice)")
        print(f"   M1 < RNN in {wins_rnn}/{n} (median {med_rnn:5.1f}x, "
              f"sign p={sign_p(wins_rnn):.4f})")
        print(f"   M1 < MLP in {wins_mlp}/{n} (median {med_mlp:5.1f}x, "
              f"sign p={sign_p(wins_mlp):.4f})")

    print("\nper-mouse tangling, unit-variance k=6:")
    print(f"  {'mouse':7s}{'n':>4}{'M1':>12}{'RNN':>12}{'MLP':>12}")
    for r in results["unit-variance|k=6"]:
        print(f"  M{r['mouse']:6s}{r['n_reaches']:4d}"
              + "".join(f"{r[s]:12.4g}" for s, _ in SYSTEMS))

    print("\nvariance held by the 6 PCs (the thing unit-variance removes):")
    print(f"  {'mouse':7s}{'M1':>12}{'RNN':>12}{'MLP':>12}")
    for r in results["raw|k=6"]:
        print(f"  M{r['mouse']:6s}" + "".join(f"{r[f'{s}_var']:12.4g}"
                                             for s, _ in SYSTEMS))

    json.dump(results, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
