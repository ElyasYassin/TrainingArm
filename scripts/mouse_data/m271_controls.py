"""
m271_controls.py
================
The three controls [[m271-joint-extremeness-not-significant]] listed as untested
in 2026-08-11, run against the corrected data (model window, v2 screen). Each
asks whether M271's least-rotational position survives removing one confound.

    1  FIT QUALITY   r2_skew tracks r2_full at rho ~ +0.98, so it may measure
                     "does any linear model fit" rather than "is it rotational".
                     Regress each metric on r2_full across the 8 mice and re-rank
                     M271 on the residual. No recomputation needed.

    2  REACH COUNT   M271 keeps 90 reaches, the other mice 3-28. Subsample it to
                     the others' median and recompute its metrics R times; report
                     where its rank lands against the other 7 held fixed.

    3  UNIT COUNT    M271 has 48 M1 units, tied-fewest, and rho(r2_skew,
                     n_neurons) ~ +0.65. Subsample EVERY mouse's M1 to 48 units
                     and recompute, R times.

Controls 2 and 3 re-run rotation_metrics.analyse_data, so they take a few
minutes. Control 3 touches M1 only -- the policies have a fixed 128 units.

Run:  cd scripts/mouse_data && conda run -n myosuite python m271_controls.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES                 # noqa: E402
from reach_quality import keep_gids                  # noqa: E402
from rotation_metrics import analyse_data            # noqa: E402

TARGET = "271"
R_SUB = 40                    # subsample repeats, control 2
R_UNIT = 25                   # subsample repeats, control 3
N_UNITS = 48                  # M271's unit count -- the floor
RNG = np.random.default_rng(0)
SYSTEMS = ["m1_new", "rnn", "mlp"]
# (key, label, sign) -- sign orients so HIGHER = LESS rotational
METRICS = [("eigscore", "Complex-eig", -1), ("antisym", "Antisymmetry", -1),
           ("r2_skew", "R2_skew", -1), ("circ", "Circulation", -1),
           ("tangling", "Tangling", +1)]
OUT = HERE / "m271_controls.json"


def rank_of(values, target_value, sgn):
    """1 = least rotational, among `values` plus the target."""
    v = np.array([sgn * x for x in values] + [sgn * target_value])
    return int(np.sum(v > v[-1]) + 1)


rows = json.load(open(HERE / "report_summary_aligned.json"))["per_mouse"]["keep"]
BY = {r["mouse"]: r for r in rows}
MICE = [r["mouse"] for r in rows]
OTHERS = [m for m in MICE if m != TARGET]
results = {}


# ── control 1: partial out r2_full ──────────────────────────────────────────
print("=" * 74)
print("1. FIT QUALITY — rank of M271 before and after partialling out r2_full")
print("=" * 74)
c1 = {}
for sk in SYSTEMS:
    x = np.array([BY[m]["diag"][sk]["r2_full"] for m in MICE])
    for mk, lab, sgn in METRICS:
        y = np.array([BY[m]["vals"][mk][sk] for m in MICE])
        raw_rank = rank_of([BY[m]["vals"][mk][sk] for m in OTHERS],
                           BY[TARGET]["vals"][mk][sk], sgn)
        b, a = np.polyfit(x, y, 1)
        res = y - (a + b * x)
        ti = MICE.index(TARGET)
        part_rank = int(np.sum(sgn * res > sgn * res[ti]) + 1)
        rho = float(np.corrcoef(x, y)[0, 1])
        c1[f"{sk}|{mk}"] = {"raw": raw_rank, "partial": part_rank, "r_with_r2full": rho}
        print(f"  {sk:7s}{lab:14s} rank {raw_rank}/8 -> {part_rank}/8"
              f"   (metric vs r2_full r={rho:+.2f})")
results["fit_quality"] = c1
print(f"\n  M1 r2_full by mouse: "
      + ", ".join(f"M{m} {BY[m]['diag']['m1_new']['r2_full']:.3f}" for m in MICE))

# ── controls 2 and 3 need the trajectories ──────────────────────────────────
traj = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
keep = set(keep_gids())
gids = {m: [g for g in traj[m] if g in keep] for m in MICE}
print("\n  kept reaches: " + ", ".join(f"M{m} {len(gids[m])}" for m in MICE))


def metrics_for(m, use_gids, unit_idx=None):
    """analyse_data for one mouse, optionally on a subset of M1 units."""
    out = {}
    for sk in SYSTEMS:
        dbc = {}
        for i, g in enumerate(use_gids):
            A = np.asarray(traj[m][g][sk], float)
            if sk == "m1_new" and unit_idx is not None:
                A = A[:, unit_idx[m]]
            dbc[i] = A
        r = analyse_data(dbc, TIMES)
        if r is None:
            return None
        out[sk] = {mk: float(r[mk]) for mk, _, _ in METRICS}
    return out


# ── control 2: reach count ──────────────────────────────────────────────────
n_target = int(np.median([len(gids[m]) for m in OTHERS]))
print("\n" + "=" * 74)
print(f"2. REACH COUNT — M271 subsampled {len(gids[TARGET])} -> {n_target} reaches, "
      f"{R_SUB} draws")
print("=" * 74)
c2 = {f"{sk}|{mk}": [] for sk in SYSTEMS for mk, _, _ in METRICS}
for it in range(R_SUB):
    pick = list(RNG.choice(gids[TARGET], size=n_target, replace=False))
    got = metrics_for(TARGET, pick)
    if got is None:
        continue
    for sk in SYSTEMS:
        for mk, _, sgn in METRICS:
            c2[f"{sk}|{mk}"].append(
                rank_of([BY[m]["vals"][mk][sk] for m in OTHERS], got[sk][mk], sgn))
    if (it + 1) % 10 == 0:
        print(f"   {it+1}/{R_SUB} draws")
print(f"\n  {'system':8s}{'metric':14s}{'full rank':>11}{'subsampled rank':>18}"
      f"{'in top 2':>10}")
c2out = {}
for sk in SYSTEMS:
    for mk, lab, sgn in METRICS:
        v = np.array(c2[f"{sk}|{mk}"])
        full = rank_of([BY[m]["vals"][mk][sk] for m in OTHERS],
                       BY[TARGET]["vals"][mk][sk], sgn)
        c2out[f"{sk}|{mk}"] = {"full": full, "median": float(np.median(v)),
                               "p25": float(np.percentile(v, 25)),
                               "p75": float(np.percentile(v, 75)),
                               "frac_top2": float(np.mean(v <= 2))}
        print(f"  {sk:8s}{lab:14s}{full:>8}/8"
              f"{np.median(v):>12.1f} [{np.percentile(v,25):.0f}-{np.percentile(v,75):.0f}]"
              f"{np.mean(v<=2):>10.0%}")
results["reach_count"] = {"n_target": n_target, "n_draws": R_SUB, "ranks": c2out}

# ── control 3: unit count ───────────────────────────────────────────────────
units = {m: np.asarray(traj[m][gids[m][0]]["m1_new"]).shape[1] for m in MICE}
print("\n" + "=" * 74)
print(f"3. UNIT COUNT — every mouse's M1 subsampled to {N_UNITS} units, "
      f"{R_UNIT} draws")
print("=" * 74)
print("  units: " + ", ".join(f"M{m} {units[m]}" for m in MICE))
c3 = {mk: [] for mk, _, _ in METRICS}
for it in range(R_UNIT):
    idx = {m: RNG.choice(units[m], size=N_UNITS, replace=False) for m in MICE}
    vals = {}
    ok = True
    for m in MICE:
        dbc = {i: np.asarray(traj[m][g]["m1_new"], float)[:, idx[m]]
               for i, g in enumerate(gids[m])}
        r = analyse_data(dbc, TIMES)
        if r is None:
            ok = False
            break
        vals[m] = {mk: float(r[mk]) for mk, _, _ in METRICS}
    if not ok:
        continue
    for mk, _, sgn in METRICS:
        c3[mk].append(rank_of([vals[m][mk] for m in OTHERS], vals[TARGET][mk], sgn))
    if (it + 1) % 5 == 0:
        print(f"   {it+1}/{R_UNIT} draws")
print(f"\n  {'metric':14s}{'full rank':>11}{'unit-matched rank':>20}{'in top 2':>10}")
c3out = {}
for mk, lab, sgn in METRICS:
    v = np.array(c3[mk])
    full = rank_of([BY[m]["vals"][mk]["m1_new"] for m in OTHERS],
                   BY[TARGET]["vals"][mk]["m1_new"], sgn)
    c3out[mk] = {"full": full, "median": float(np.median(v)),
                 "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
                 "frac_top2": float(np.mean(v <= 2))}
    print(f"  {lab:14s}{full:>8}/8{np.median(v):>14.1f} "
          f"[{np.percentile(v,25):.0f}-{np.percentile(v,75):.0f}]{np.mean(v<=2):>10.0%}")
results["unit_count"] = {"n_units": N_UNITS, "n_draws": R_UNIT,
                         "units_per_mouse": units, "ranks": c3out}

json.dump(results, open(OUT, "w"), indent=1)
print(f"\nWrote {OUT.name}")
