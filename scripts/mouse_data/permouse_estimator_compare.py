"""
permouse_estimator_compare.py
=============================
Averaging over reach subsets instead of taking the best 8.

How a mouse's rotation metric is estimated changes the answer, and the original
pipeline made the least defensible choice. Three estimators compared on the same
mice, same reaches, same networks:

  best8      pass every reach and let analyse_data's _select_best keep the 8 with
             the highest rotationality score (aspect x monotonicity x
             speed_consistency x mean_omega). This is what the original per-mouse
             / all8 scheme does -- and the selection runs SEPARATELY for M1 and
             for each network, so the two sides may be scored on different
             reaches. Ranking each system by rotationality and then correlating
             their rotation metrics pushes toward correlation by construction.

  draw       one random 8-reach subset per draw, identical reaches for every
             system; the summary is the median of the per-draw correlations.
             This is what seed_correlation.py does.

  average    the same random subsets, but the metric is AVERAGED over draws to
             give one less-noisy value per mouse, and a single correlation is
             then taken across mice. Averaging cuts the per-mouse measurement
             noise that otherwise attenuates the correlation (regression
             dilution), so this is the cleanest of the three.

For each estimator: the raw R2_skew correlation, the RGR ratio, and the partial
correlation r(M1_skew, NET_skew | M1_full, NET_full) -- the last being the one
that says whether anything ROTATIONAL corresponds once linear fittability is
accounted for.

best8 is computed here; draw and average are read from the cached draws in
rotation_strength_points.pkl, so no subset recomputation is needed.

Outputs:
    permouse_estimator_compare.json

Run:  cd scripts/mouse_data && conda run -n myosuite python permouse_estimator_compare.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp, t as tdist

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear"), ("pure_rnn", "vanilla RNN"),
        ("mlp", "feedforward")]
PTS = HERE / "rotation_strength_points.pkl"
BEST8 = HERE / "permouse_best8.pkl"
OUT = HERE / "permouse_estimator_compare.json"


def partial_corr(x, y, Z):
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x))] + [np.asarray(z, float) for z in Z])
    if len(x) - Z.shape[1] < 2:
        return np.nan
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def vals_of(r):
    sk, fu = float(r["r2_skew"]), float(r["r2_full"])
    return {"skew": sk, "full": fu,
            "rgr": sk / fu if np.isfinite(fu) and fu > 0.01 else np.nan}


def build_best8(al, sd, pool, keys):
    """Pass every reach so _select_best keeps the 8 most rotational, per system."""
    if BEST8.exists():
        return pickle.load(open(BEST8, "rb"))
    systems = ["m1"] + keys
    out = {}
    for m in sorted(pool, key=int):
        gids = pool[m]
        rec = {}
        ok = True
        for s in systems:
            src = al[m] if s == "m1" else sd[m]
            sub = "m1_new" if s == "m1" else s
            r = analyse_data({i: src[g][sub] for i, g in enumerate(gids)}, TIMES)
            if r is None:
                ok = False
                break
            rec[s] = vals_of(r)
        if ok:
            out[m] = rec
        print(f"  best8 M{m}: {len(gids)} reaches -> best 8 per system")
    pickle.dump(out, BEST8.open("wb"))
    return out


def corr_set(m1, net):
    """raw / rgr / partial from per-mouse value dicts."""
    sk1 = np.array([v["skew"] for v in m1]); fu1 = np.array([v["full"] for v in m1])
    rg1 = np.array([v["rgr"] for v in m1])
    sk2 = np.array([v["skew"] for v in net]); fu2 = np.array([v["full"] for v in net])
    rg2 = np.array([v["rgr"] for v in net])
    out = {}
    g = np.isfinite(sk1) & np.isfinite(sk2)
    out["raw"] = float(pearsonr(sk1[g], sk2[g])[0]) if g.sum() >= 4 else np.nan
    g = np.isfinite(rg1) & np.isfinite(rg2)
    out["rgr"] = float(pearsonr(rg1[g], rg2[g])[0]) if g.sum() >= 4 else np.nan
    g = np.isfinite(sk1) & np.isfinite(sk2) & np.isfinite(fu1) & np.isfinite(fu2)
    out["partial"] = (partial_corr(sk1[g], sk2[g], [fu1[g], fu2[g]])
                      if g.sum() >= 6 else np.nan)
    return out


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in sd.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    keys = [f"{t}|{s}" for t, _ in ARCH for s in SEEDS]

    if not PTS.exists():
        raise SystemExit("run rotation_strength_partial.py first")
    draws = pickle.load(open(PTS, "rb"))["per-mouse"]["draws"]
    print(f"{len(pool)} mice, {len(draws)} cached draws, {len(keys)} networks\n")
    best8 = build_best8(al, sd, pool, keys)

    # ---- the averaged estimator: mean metric per mouse over draws ----------
    mice = sorted({m for d in draws for m in d}, key=int)
    avg = {}
    for m in mice:
        present = [d[m] for d in draws if m in d]
        if not present:
            continue
        avg[m] = {s: {k: float(np.nanmean([p[s][k] for p in present]))
                      for k in ("skew", "full", "rgr")}
                  for s in present[0]}
    print(f"averaged estimator: {len(avg)} mice, "
          f"{np.mean([sum(m in d for d in draws) for m in avg]):.0f} draws each\n")

    results = {}
    print(f"{'='*96}")
    print("per-mouse R2_skew correlation with M1, by how the mouse value is estimated")
    print(f"{'='*96}")
    print(f"  {'estimator':10s}{'architecture':16s}{'raw':>9}{'RGR':>9}"
          f"{'partial':>9}{'p(partial)':>12}{'+ve seeds':>11}")
    for est in ("best8", "draw", "average"):
        for tag, lab in ARCH:
            per_seed = []
            for s in SEEDS:
                key = f"{tag}|{s}"
                if est == "best8":
                    ms = [m for m in sorted(best8, key=int) if key in best8[m]]
                    if len(ms) < 4:
                        continue
                    per_seed.append(corr_set([best8[m]["m1"] for m in ms],
                                             [best8[m][key] for m in ms]))
                elif est == "average":
                    ms = [m for m in mice if m in avg and key in avg[m]]
                    if len(ms) < 4:
                        continue
                    per_seed.append(corr_set([avg[m]["m1"] for m in ms],
                                             [avg[m][key] for m in ms]))
                else:
                    vals = []
                    for d in draws:
                        ms = sorted(d)
                        vals.append(corr_set([d[m]["m1"] for m in ms],
                                             [d[m][key] for m in ms]))
                    per_seed.append({k: float(np.nanmedian([v[k] for v in vals]))
                                     for k in ("raw", "rgr", "partial")})
            if not per_seed:
                continue
            agg = {}
            for k in ("raw", "rgr", "partial"):
                v = np.array([d[k] for d in per_seed], float)
                v = v[np.isfinite(v)]
                agg[k] = float(v.mean()) if v.size else np.nan
                if k == "partial" and v.size >= 3:
                    agg["p_partial"] = float(ttest_1samp(v, 0.0)[1])
                    agg["n_pos"] = int((v > 0).sum())
                    agg["n"] = int(v.size)
            results[f"{est}|{lab}"] = agg
            star = " *" if agg.get("p_partial", 1) < 0.05 else ""
            print(f"  {est:10s}{lab:16s}{agg['raw']:+9.3f}{agg['rgr']:+9.3f}"
                  f"{agg['partial']:+9.3f}{agg.get('p_partial', np.nan):12.4f}"
                  f"{agg.get('n_pos', 0):6d}/{agg.get('n', 0)}{star}")
        print()

    json.dump(results, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")

    print(f"\n{'='*96}\nWHAT THE SELECTION WAS WORTH\n{'='*96}")
    for tag, lab in ARCH:
        b = results.get(f"best8|{lab}", {}).get("raw", np.nan)
        a = results.get(f"average|{lab}", {}).get("raw", np.nan)
        print(f"  {lab:16s} best8 {b:+.3f}   averaged {a:+.3f}   "
              f"difference {b - a:+.3f}")


if __name__ == "__main__":
    main()
