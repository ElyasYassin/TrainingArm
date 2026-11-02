"""
qc_robustness.py
================
Guards the main QC-filtered result against one specific confound.

rotation_metrics.analyse_data() runs on the BEST-8 reaches. After the quality
filter, M159 keeps only 3 reaches and M164 only 7 -- so those two mice are
analysed with fewer jPCA conditions than the other six, which all still get a
full 8. Metrics that depend on the size of the point cloud (tangling max-Q
above all, since it is a max over pairwise ratios) are therefore not directly
comparable across mice in the 'keep' variant.

Those two mice also moved the most between variants (M159 m1 eigscore
0.395 -> 0.620, M164 0.482 -> 0.784), so they could be driving the collapse of
the M1 correlations on their own.

This script re-runs the per-mouse correlations on the 6 mice that retain a
full best-8 pool, and reports the condition count actually used per mouse.
Reads the cached qc_permouse.pkl -- no recomputation.

Run:  cd scripts/mouse_data && python qc_robustness.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from rotation_metrics import N_BEST

HERE = Path(__file__).parent
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
PAIRS = [("mlp", "m1_new", "MLP-M1"), ("rnn", "m1_new", "RNN-M1"), ("rnn", "mlp", "RNN-MLP")]


def corr(rows, mkey, xk, yk):
    x = np.array([r["vals"][mkey][xk] for r in rows], float)
    y = np.array([r["vals"][mkey][yk] for r in rows], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    return dict(r=float(r), p=float(p), rho=float(rho), p_rho=float(ps), n=int(len(x)))


def main():
    rows = pickle.load(open(HERE / "qc_permouse.pkl", "rb"))

    print("conditions actually used by analyse_data (min(n_reaches, best-8)):")
    print(f"{'mouse':<7}{'n_all':>7}{'cond_all':>10}{'n_keep':>8}{'cond_keep':>11}  {'full pool?':>11}")
    keep_by_mouse = {r["mouse"]: r for r in rows["keep"]}
    short = []
    for ra in sorted(rows["all"], key=lambda r: int(r["mouse"])):
        m = ra["mouse"]
        rk = keep_by_mouse.get(m)
        na, nk = ra["n_reaches"], (rk["n_reaches"] if rk else 0)
        ca, ck = min(na, N_BEST), min(nk, N_BEST)
        full = ck == N_BEST
        if not full:
            short.append(m)
        print(f"{m:<7}{na:>7}{ca:>10}{nk:>8}{ck:>11}  {'yes' if full else 'NO':>11}")
    print(f"\nmice without a full best-{N_BEST} pool after filtering: {short}")

    subsets = {
        "keep_all8":     rows["keep"],
        "keep_full8":    [r for r in rows["keep"] if r["mouse"] not in short],
        "all_matched6":  [r for r in rows["all"] if r["mouse"] not in short],
    }
    out = []
    print(f"\n{'metric':<13}{'pair':<9}"
          f"{'r_all8':>8}{'p':>7}{'n':>4} |{'r_full8':>9}{'p':>7}{'n':>4} |"
          f"{'r_allmatch':>12}{'p':>7}{'n':>4}")
    for mkey, mlab in METRICS:
        for xk, yk, plab in PAIRS:
            cells = []
            for name in ("keep_all8", "keep_full8", "all_matched6"):
                c = corr(subsets[name], mkey, xk, yk)
                cells.append(c)
                if c:
                    out.append(dict(subset=name, metric=mlab, pair=plab, **c))
            f = lambda c: (f"{c['r']:>+8.2f}{c['p']:>7.3f}{c['n']:>4}" if c else f"{'--':>8}{'':>7}{'':>4}")
            print(f"{mlab:<13}{plab:<9}{f(cells[0])} |{f(cells[1]):>9} |{f(cells[2]):>12}")

    json.dump(out, open(HERE / "report_summary_qc_robustness.json", "w"), indent=1)
    print("\nWrote report_summary_qc_robustness.json")

    sig = [o for o in out if o["subset"] == "keep_full8" and o["pair"] != "RNN-MLP" and o["p"] < 0.05]
    print(f"\nsignificant M1<->model correlations on the 6 full-pool mice: {len(sig)}")
    for s in sig:
        print(f"   {s['metric']} {s['pair']}: r={s['r']:+.2f} p={s['p']:.3f}")


if __name__ == "__main__":
    main()
