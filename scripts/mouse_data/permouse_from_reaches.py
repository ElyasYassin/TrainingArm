"""
permouse_from_reaches.py
========================
Per-mouse rotation levels built the straightforward way: score every reach on
its own, then average over that mouse's reaches.

This is a different estimator from the one the report uses. granularity_full.py
draws 8 reaches, runs ONE jPCA fit treating those 8 as conditions, scores the
subset, and repeats 25 times -- so its "rotation" is structure shared ACROSS a
mouse's reaches. Here each reach gets its own score (its own PCs, its own
dynamics matrix, jPCA's skew_sym_regress for the skew fit) and the mouse value
is the median over reaches. The two disagree: for M1 circulation they rank the
six comparable mice in nearly opposite order (Spearman -0.03, Pearson -0.66).

What this estimator buys:
  * every reach measured identically -- no nj=2 vs nj=4 mismatch, so M159 (3
    reaches) and M164 (7) are simply small samples rather than a different
    measurement, and all 8 mice are usable
  * every reach used, not subsets of 8 -- M271 contributes all 90
  * a per-mouse standard error that actually means something (spread over that
    mouse's own reaches)

What it costs: it cannot see rotation that exists only across reaches, which is
what jPCA was built to find.

Computes M1, the kinematics, and all 80 seed networks (4 architectures x 20
seeds) on the v2 reach set.

Outputs:
    permouse_from_reaches.json     per-mouse median/mean/sem per system per metric

Run:  cd scripts/mouse_data && conda run -n myosuite python permouse_from_reaches.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import reach_all_metrics as RAM                                # noqa: E402
from reach_all_metrics import METRICS, EXTRA, reach_metrics    # noqa: E402
from reach_quality import keep_gids                            # noqa: E402

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
MIN_REACHES = 3            # every reach is measured the same way, so the floor
                           # is only about sample size, not comparability
OUT = HERE / "permouse_from_reaches.json"
KEYS = [k for k, _ in METRICS + EXTRA]


def summarise(vals):
    """vals: (n_reaches,) -> median, mean, sem, n"""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(median=None, mean=None, sem=None, n=0)
    return dict(median=float(np.median(v)), mean=float(v.mean()),
                sem=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None,
                n=int(v.size))


def main():
    # --raw turns off the per-unit z-score before PCA. M1 is already z-scored in
    # its cache, so this changes the networks and kinematics only.
    raw = "--raw" in sys.argv
    RAM.NORMALIZE = not raw
    out_path = HERE / ("permouse_from_reaches_raw.json" if raw
                       else "permouse_from_reaches.json")
    print(f"per-unit z-score before PCA: {RAM.NORMALIZE}")

    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    print("loading traj_seeds.pkl (1.6 GB) ...")
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = keep_gids("v2")

    pool = {}
    for m in sorted(al, key=int):
        g = sorted(x for x in al[m]
                   if x in keep and x in sd.get(m, {}) and x in wk.get(m, {}))
        if len(g) >= MIN_REACHES:
            pool[m] = g
    mice = sorted(pool, key=int)
    print(f"{len(mice)} mice: " + ", ".join(f"M{m}({len(pool[m])})" for m in mice))

    nets = [f"{t}|{s}" for t, _ in ARCHS for s in SEEDS]
    systems = ["m1", "kin"] + nets
    print(f"{len(systems)} systems x {sum(len(g) for g in pool.values())} reaches\n")

    out = {"min_reaches": MIN_REACHES, "mice": mice, "normalized": RAM.NORMALIZE,
           "n_reaches": {m: len(pool[m]) for m in mice},
           "seeds": SEEDS, "levels": {}}

    for m in mice:
        out["levels"][m] = {}
        for sysk in systems:
            if sysk == "m1":
                src, key = al[m], "m1_new"
            elif sysk == "kin":
                src, key = wk[m], "kin"
            else:
                src, key = sd[m], sysk
            per = [reach_metrics(np.asarray(src[g][key], float)) for g in pool[m]]
            out["levels"][m][sysk] = {
                k: summarise([p[k] for p in per]) for k in KEYS}
        print(f"   M{m:<5} done ({len(pool[m])} reaches x {len(systems)} systems)")

    json.dump(out, out_path.open("w"), indent=1)
    print(f"\nwrote {out_path.name}")


if __name__ == "__main__":
    main()
