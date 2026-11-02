"""
signal_rotation_report.py
=========================
Run the full rotation pipeline -- 5 metrics x 5 data-point schemes -- over five
populations instead of three, adding the OpenSim solve's muscle output and
sensory feedback alongside M1 and the two policy hidden states.

    m1_new     M1, windowed to [onset, onset + 1/3 s]     (traj_by_mouse_aligned)
    rnn, mlp   policy hidden states                        (traj_by_mouse_aligned)
    muscle     21 muscle activations                       (traj_signals)
    feedback   6 joint angles + 6 joint velocities         (traj_signals)

All five are on the same physical interval and the same reaches, so every pair
is directly comparable. All 10 pairs are computed and stored; the report
presents the ones involving muscle and feedback.

Caveat carried into every result here: the muscle activations and joint states
are an OpenSim *solution*, not a measurement. The solver minimises an effort
term, so smoothness in the muscle traces is partly a property of the objective.

Caches (delete to recompute -- they are loaded unconditionally):
    signal_permouse.pkl, signal_chunks_K10.pkl, signal_chunks_K5.pkl
Output:
    report_summary_signals.json

Run:  cd scripts/mouse_data && conda run -n myosuite python signal_rotation_report.py
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES, MIN_REACHES        # noqa: E402
from reach_quality import keep_gids                      # noqa: E402
from rotation_metrics import analyse_data                # noqa: E402

SYSTEMS = ["m1_new", "rnn", "mlp", "muscle", "feedback"]
LABEL = {"m1_new": "M1", "rnn": "RNN", "mlp": "MLP",
         "muscle": "Muscle", "feedback": "Feedback"}
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
SCHEMES = ("all8", "no_outlier", "extremes", "chunks10", "chunks5")
VARIANTS = ("all", "keep")
OUT = HERE / "report_summary_signals.json"


def load_traj():
    """Merge the aligned M1/policy trajectories with the OpenSim signals."""
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sig = pickle.load(open(HERE / "traj_signals.pkl", "rb"))
    traj, dropped = {}, 0
    for m in al:
        for g in al[m]:
            if m not in sig or g not in sig[m]:
                dropped += 1
                continue
            traj.setdefault(m, {})[g] = {**al[m][g], **sig[m][g]}
    if dropped:
        print(f"  {dropped} reaches had no OpenSim solve and were dropped")
    return traj


def reach_sets(traj):
    keep = set(keep_gids())
    out = {}
    for variant in VARIANTS:
        out[variant] = {m: [g for g in sorted(traj[m])
                            if variant == "all" or g in keep]
                        for m in traj}
        out[variant] = {m: g for m, g in out[variant].items() if len(g) >= MIN_REACHES}
    return out


def analyse(traj, m, gids):
    vals, diag = {}, {}
    for sysk in SYSTEMS:
        r = analyse_data({i: traj[m][g][sysk] for i, g in enumerate(gids)}, TIMES)
        if r is None:
            return None, None
        for mk, _ in METRICS:
            vals.setdefault(mk, {})[sysk] = float(r[mk])
        diag[sysk] = {"r2_full": float(r["r2_full"]), "n_total": int(r["n_total"])}
    return vals, diag


def per_mouse_rows(traj, sets):
    cache = HERE / "signal_permouse.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for variant in VARIANTS:
        rows = []
        print(f"\nper-mouse [{variant}]:")
        for m in sorted(sets[variant], key=int):
            gids = sets[variant][m]
            vals, diag = analyse(traj, m, gids)
            if vals is None:
                print(f"  M{m}: analyse_data returned None -> skipped")
                continue
            rows.append({"mouse": m, "n_reaches": len(gids), "vals": vals, "diag": diag})
            print(f"  M{m}: n={len(gids):>3}  "
                  + "  ".join(f"{LABEL[s]} tang={vals['tangling'][s]:>9,.0f}"
                              for s in ("m1_new", "muscle", "feedback")))
        out[variant] = rows
    pickle.dump(out, cache.open("wb"))
    return out


def chunk_rows(traj, sets, K):
    cache = HERE / f"signal_chunks_K{K}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for variant in VARIANTS:
        pts = []
        print(f"\nchunks [{variant}, K={K}]:")
        for m in sorted(sets[variant], key=int):
            gids = sets[variant][m]
            for c in range(len(gids) // K):
                vals, _ = analyse(traj, m, gids[c * K:(c + 1) * K])
                if vals is not None:
                    pts.append({"mouse": m, "n_reaches": K, "vals": vals})
        print(f"  {len(pts)} chunks")
        out[variant] = pts
    pickle.dump(out, cache.open("wb"))
    return out


def scheme_points(scheme, rows, chunks, mkey):
    if scheme == "chunks10":
        return chunks[10]
    if scheme == "chunks5":
        return chunks[5]
    if scheme == "all8":
        return rows
    if scheme == "no_outlier":
        return [r for r in rows if r["mouse"] != "271"]
    if scheme == "extremes":
        # selected on M1, as in the existing pipeline, so the scheme means the
        # same thing across every report
        v = [(r, r["vals"][mkey]["m1_new"]) for r in rows
             if np.isfinite(r["vals"][mkey]["m1_new"])]
        v.sort(key=lambda t: t[1])
        return [t[0] for t in v[:2] + v[-2:]]
    raise ValueError(scheme)


def corr(pts, mkey, xk, yk):
    x = np.array([p["vals"][mkey][xk] for p in pts], float)
    y = np.array([p["vals"][mkey][yk] for p in pts], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    return dict(r=float(r), p=float(p), rho=float(rho), p_rho=float(ps), n=int(len(x)))


def main():
    traj = load_traj()
    print(f"merged trajectories: {len(traj)} mice, "
          f"{sum(len(v) for v in traj.values())} reaches, systems {SYSTEMS}")
    sets = reach_sets(traj)
    for v in VARIANTS:
        print(f"  {v}: {sum(len(g) for g in sets[v].values())} reaches "
              f"over {len(sets[v])} mice")

    rows = per_mouse_rows(traj, sets)
    chunks = {K: chunk_rows(traj, sets, K) for K in (10, 5)}

    summary = []
    for variant in VARIANTS:
        ch = {K: chunks[K][variant] for K in (10, 5)}
        for scheme in SCHEMES:
            for mkey, mlab in METRICS:
                pts = scheme_points(scheme, rows[variant], ch, mkey)
                for a, b in combinations(SYSTEMS, 2):
                    res = corr(pts, mkey, a, b)
                    if res:
                        summary.append(dict(variant=variant, scheme=scheme,
                                            metric=mlab,
                                            pair=f"{LABEL[a]}-{LABEL[b]}",
                                            x=a, y=b, **res))
    json.dump({"summary": summary,
               "per_mouse": {v: rows[v] for v in VARIANTS},
               "systems": SYSTEMS, "labels": LABEL},
              open(OUT, "w"), indent=1)

    print(f"\nWrote {OUT.name}: {len(summary)} correlations")
    for variant in VARIANTS:
        n = sum(1 for s in summary if s["variant"] == variant)
        k = sum(1 for s in summary if s["variant"] == variant and s["p"] < 0.05)
        print(f"  {variant:5s}: {k}/{n} significant at p<0.05 "
              f"({100*k/n:.0f}%, chance is 5%)")

    # the descriptive result: where each population sits on each metric
    print("\nper-mouse medians, good reaches:")
    kr = rows["keep"]
    print(f"  {'metric':14s}" + "".join(f"{LABEL[s]:>12}" for s in SYSTEMS))
    for mk, lab in METRICS:
        vals = [np.median([r["vals"][mk][s] for r in kr]) for s in SYSTEMS]
        fmt = ",.0f" if mk == "tangling" else ".3f"
        print(f"  {lab:14s}" + "".join(f"{v:>12{fmt}}" for v in vals))


if __name__ == "__main__":
    main()
