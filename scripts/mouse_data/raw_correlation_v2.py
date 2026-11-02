"""
raw_correlation_v2.py
=====================
The correlation as the original pipeline computes it, on the v2 networks.
No controls: per-system best-8 reach selection is left in, one point per mouse,
Pearson and Spearman across the 8 mice.

This is the number the standard analysis produces. It is reported here without
the corrections applied elsewhere so the raw and controlled versions can be
compared directly -- see M1_NETWORK_CORRELATION.pdf for what changes.

Outputs:
    raw_correlation_v2.json

Run:  cd scripts/mouse_data && conda run -n myosuite python raw_correlation_v2.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
MODELS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
          ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
OUT = HERE / "raw_correlation_v2.json"


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))   # M1
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))                 # v2 nets
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in v2.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    mice = sorted(pool, key=int)
    print(f"{len(mice)} mice, good reaches, v2 networks")
    print("per-system best-8 selection left in place (no control applied)\n")

    vals = {}
    for m in mice:
        g = pool[m]
        rec = {}
        r = analyse_data({i: al[m][x]["m1_new"] for i, x in enumerate(g)}, TIMES)
        rec["m1_new"] = {mk: float(r[mk]) for mk, _ in METRICS}
        for s, _ in MODELS:
            rr = analyse_data({i: v2[m][x][s] for i, x in enumerate(g)}, TIMES)
            rec[s] = {mk: float(rr[mk]) for mk, _ in METRICS}
        vals[m] = rec

    out, sig = {}, []
    print(f"  {'metric':14s}{'network':9s}{'Pearson r':>11}{'p':>8}"
          f"{'Spearman':>11}{'p':>8}")
    print("  " + "-" * 61)
    for mk, mlab in METRICS:
        for s, slab in MODELS:
            x = np.array([vals[m][s][mk] for m in mice])
            y = np.array([vals[m]["m1_new"][mk] for m in mice])
            r, p = pearsonr(x, y)
            rho, ps = spearmanr(x, y)
            mark = " *" if p < 0.05 or ps < 0.05 else ""
            print(f"  {mlab:14s}{slab:9s}{r:+11.2f}{p:8.3f}{rho:+11.2f}{ps:8.3f}{mark}")
            out[f"{mlab}|{slab}"] = {"r": float(r), "p": float(p),
                                     "rho": float(rho), "p_rho": float(ps)}
            if p < 0.05 or ps < 0.05:
                sig.append((mlab, slab, r, p, rho, ps))
        print()

    n = len(METRICS) * len(MODELS)
    print("=" * 63)
    print(f"{len(sig)} of {n} significant on either coefficient "
          f"(chance at alpha=0.05: about {n * 0.05:.0f})")
    for mlab, slab, r, p, rho, ps in sig:
        print(f"  {mlab} / {slab}: r={r:+.2f} p={p:.3f}, rho={rho:+.2f} p={ps:.3f}")

    print("\nper-mouse values")
    for mk, mlab in METRICS:
        f = ",.0f" if mk == "tangling" else ".3f"
        print(f"\n  {mlab}")
        print(f"    {'mouse':7s}{'M1':>12}" + "".join(f"{l:>12}" for _, l in MODELS))
        for m in mice:
            print(f"    M{m:6s}{vals[m]['m1_new'][mk]:>12{f}}"
                  + "".join(f"{vals[m][s][mk]:>12{f}}" for s, _ in MODELS))

    json.dump({"mice": mice, "results": out,
               "per_mouse": {m: vals[m] for m in mice}}, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
