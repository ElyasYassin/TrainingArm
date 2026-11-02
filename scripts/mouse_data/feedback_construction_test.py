"""
feedback_construction_test.py
=============================
The `feedback` population is 6 joint angles stacked with their own 6 joint
velocities. A variable plotted against its own derivative traces a circle in the
phase plane *by construction* -- so any rotation metric run on [theta, theta_dot]
inherits rotation that is calculus, not dynamics.

This splits the population three ways and re-runs the metrics on each:

    angles only (6)   theta
    speeds only (6)   theta_dot
    both (12)         the population used in signal_rotation_report.py

If the "both" column is inflated relative to each half, the rotation is coming
from the pairing. That bears directly on the claim that proprioceptive feedback
shows rotational dynamics, since feedback is conventionally built exactly this
way (joint angles/velocities, fiber lengths/velocities).

Outputs:
    feedback_construction.json    per-mouse values for all 5 metrics x 3 builds

Run:  cd scripts/mouse_data && conda run -n myosuite python feedback_construction_test.py
"""
from __future__ import annotations

import json
import pickle
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES, MIN_REACHES   # noqa: E402
from reach_quality import keep_gids                 # noqa: E402
from rotation_metrics import analyse_data           # noqa: E402

BUILDS = {"angles": slice(0, 6), "speeds": slice(6, 12), "both": slice(0, 12)}
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
OUT = HERE / "feedback_construction.json"


def main():
    sig = pickle.load(open(HERE / "traj_signals.pkl", "rb"))
    keep = set(keep_gids())
    rows = {b: [] for b in BUILDS}

    for m in sorted(sig, key=int):
        gids = [g for g in sorted(sig[m]) if g in keep]
        if len(gids) < MIN_REACHES:
            continue
        for b, sl in BUILDS.items():
            r = analyse_data({i: sig[m][g]["feedback"][:, sl]
                              for i, g in enumerate(gids)}, TIMES)
            if r is None:
                continue
            rows[b].append({"mouse": m, "n_reaches": len(gids),
                            "vals": {mk: float(r[mk]) for mk, _ in METRICS}})

    med = {b: {mk: st.median([x["vals"][mk] for x in rows[b]])
               for mk, _ in METRICS} for b in BUILDS}

    print("feedback metrics by construction (median over "
          f"{len(rows['both'])} mice, good reaches)")
    print(f"  {'metric':14s}" + "".join(f"{b + '(' + str(6 if b != 'both' else 12) + ')':>14}"
                                        for b in BUILDS) + f"{'both / max(half)':>18}")
    for mk, lab in METRICS:
        f = ",.0f" if mk == "tangling" else ".3f"
        halves = max(med["angles"][mk], med["speeds"][mk])
        ratio = med["both"][mk] / halves if halves else float("nan")
        print(f"  {lab:14s}" + "".join(f"{med[b][mk]:>14{f}}" for b in BUILDS)
              + f"{ratio:>18.2f}x")

    json.dump({"per_mouse": rows, "median": med,
               "builds": {b: [6 if b != "both" else 12] for b in BUILDS}},
              open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
