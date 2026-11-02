"""
simple_correlation.py
=====================
The straightforward test: one point per mouse, correlate each rotation metric
between M1 and each trained architecture.

    8 mice x 5 metrics x 4 architectures, Pearson and Spearman.

No data-point schemes, no chunking, no mixed models. Each mouse contributes one
M1 value and one model value per metric, and we ask whether they covary across
animals. That is the question in its plainest form and the animals are the
independent unit.

Reads variant_permouse.pkl (good reaches, model window). Recomputes nothing.

Run:  cd scripts/mouse_data && conda run -n myosuite python simple_correlation.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
MODELS = [("rnn", "RNN (GRU+MLP)"), ("gru_linear", "GRU+linear"),
          ("pure_rnn", "pure RNN"), ("mlp", "MLP")]
OUT = HERE / "simple_correlation.json"


def main():
    rows = pickle.load(open(HERE / "variant_permouse.pkl", "rb"))["keep"]
    mice = [r["mouse"] for r in rows]
    n = len(rows)
    print(f"{n} mice: {', '.join('M' + m for m in mice)}")
    print("one point per mouse, good reaches, model window\n")

    results, sig = {}, []
    print(f"  {'metric':14s}{'architecture':16s}"
          f"{'Pearson r':>11}{'p':>8}   {'Spearman':>10}{'p':>8}")
    print("  " + "-" * 67)
    for mk, mlab in METRICS:
        for sysk, slab in MODELS:
            x = np.array([r["vals"][mk][sysk] for r in rows], float)
            y = np.array([r["vals"][mk]["m1_new"] for r in rows], float)
            ok = np.isfinite(x) & np.isfinite(y)
            r, p = pearsonr(x[ok], y[ok])
            rho, ps = spearmanr(x[ok], y[ok])
            star = " *" if p < 0.05 or ps < 0.05 else ""
            print(f"  {mlab:14s}{slab:16s}{r:+11.2f}{p:8.3f}   "
                  f"{rho:+10.2f}{ps:8.3f}{star}")
            results[f"{mlab}|{slab}"] = {"r": float(r), "p": float(p),
                                         "rho": float(rho), "p_rho": float(ps),
                                         "n": int(ok.sum())}
            if p < 0.05 or ps < 0.05:
                sig.append((mlab, slab, r, p, rho, ps))
        print()

    total = len(METRICS) * len(MODELS)
    print("=" * 71)
    print(f"{len(sig)} of {total} tests reach p<0.05 on either coefficient")
    print(f"expected by chance at alpha=0.05: about {total * 0.05:.0f}")
    if sig:
        print()
        for mlab, slab, r, p, rho, ps in sig:
            print(f"  {mlab} / {slab}: r={r:+.2f} p={p:.3f}, "
                  f"rho={rho:+.2f} p={ps:.3f}")
    print()
    print("per-mouse values, for reference")
    for mk, mlab in METRICS:
        f = ",.0f" if mk == "tangling" else ".3f"
        print(f"\n  {mlab}")
        print(f"    {'mouse':7s}{'M1':>12}" + "".join(f"{s:>16}" for _, s in MODELS))
        for r in rows:
            print(f"    M{r['mouse']:6s}{r['vals'][mk]['m1_new']:>12{f}}"
                  + "".join(f"{r['vals'][mk][s]:>16{f}}" for s, _ in MODELS))

    json.dump({"n_mice": n, "mice": mice, "results": results}, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
