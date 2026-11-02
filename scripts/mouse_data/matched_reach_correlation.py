"""
matched_reach_correlation.py
============================
Rerun the simple M1-vs-model correlation with the reach-selection step removed.

The problem. rotation_metrics._select_best picks the 8 most rotational reaches
PER SYSTEM, using that system's own jPCA score. So M1's metric is computed on
M1's most rotational trials and a network's on the network's most rotational
trials -- for M271 the M1 and MLP selections share ZERO reaches. Every M1<->model
correlation reported so far compares the two populations measured on largely
disjoint trials from the same animal.

The fix. Use the SAME reaches for every system, drawn without reference to any
system's rotationality. Condition count is held at 8 to match the existing
design (mice with fewer kept reaches use all of them). Because "which 8" is
arbitrary, the whole correlation is recomputed over N_DRAW independent random
draws and the distribution is reported -- a correlation that only appears for
some draws is not a correlation.

Reads traj_by_mouse_aligned.pkl and traj_variants.pkl. Recomputes the metrics
(that is the point) but changes nothing on disk.

Outputs:
    matched_reach_correlation.json

Run:  cd scripts/mouse_data && conda run -n myosuite python matched_reach_correlation.py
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

from arch_rotation_corr import TIMES                 # noqa: E402
from reach_quality import keep_gids                  # noqa: E402
from rotation_metrics import analyse_data            # noqa: E402

N_COND = 8          # conditions per mouse, matching the existing design
N_DRAW = 10         # independent random draws of which reaches
SEED = 0
SYSTEMS = ["m1_new", "rnn", "gru_linear", "pure_rnn", "mlp"]
LABEL = {"m1_new": "M1", "rnn": "RNN", "gru_linear": "GRUlin",
         "pure_rnn": "pureRNN", "mlp": "MLP"}
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
OUT = HERE / "matched_reach_correlation.json"


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    nv = pickle.load(open(HERE / "traj_variants.pkl", "rb"))
    keep = set(keep_gids())
    pool = {}
    for m in al:
        g = [x for x in sorted(al[m]) if x in keep and x in nv.get(m, {})]
        if len(g) >= 3:
            pool[m] = g
    mice = sorted(pool, key=int)
    print(f"{len(mice)} mice, kept reaches: "
          + ", ".join(f"M{m}={len(pool[m])}" for m in mice))
    print(f"{N_COND} conditions per mouse, {N_DRAW} random draws, "
          f"identical reaches across all {len(SYSTEMS)} systems\n")

    rng = np.random.default_rng(SEED)
    draws = []
    for d in range(N_DRAW):
        vals = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            per_sys = {}
            for s in SYSTEMS:
                src = nv[m] if s in ("gru_linear", "pure_rnn") else al[m]
                r = analyse_data({i: src[x][s] for i, x in enumerate(take)}, TIMES)
                if r is None:
                    per_sys = None
                    break
                per_sys[s] = {mk: float(r[mk]) for mk, _ in METRICS}
            if per_sys:
                vals[m] = per_sys
        draws.append(vals)
        print(f"  draw {d + 1}/{N_DRAW}: {len(vals)} mice")

    # ---- correlate, one point per mouse, for every draw --------------------
    out = {}
    print(f"\n{'='*82}")
    print("M1 vs each architecture, SAME reaches on both sides")
    print(f"median Pearson r over {N_DRAW} draws, with the range, and how often p<0.05")
    print(f"{'='*82}")
    print(f"  {'metric':14s}{'model':9s}{'median r':>10}{'range':>18}"
          f"{'p<0.05':>9}{'median p':>10}")
    for mk, mlab in METRICS:
        for s in SYSTEMS[1:]:
            rs, ps, rhos = [], [], []
            for vals in draws:
                ms = [m for m in mice if m in vals]
                x = np.array([vals[m][s][mk] for m in ms])
                y = np.array([vals[m]["m1_new"][mk] for m in ms])
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 3:
                    continue
                r, p = pearsonr(x[ok], y[ok])
                rho, _ = spearmanr(x[ok], y[ok])
                rs.append(r); ps.append(p); rhos.append(rho)
            if not rs:
                continue
            hit = sum(1 for p in ps if p < 0.05)
            print(f"  {mlab:14s}{LABEL[s]:9s}{np.median(rs):+10.2f}"
                  f"   [{min(rs):+.2f}, {max(rs):+.2f}]"
                  f"{hit:>7}/{len(ps)}{np.median(ps):>10.3f}")
            out[f"{mlab}|{LABEL[s]}"] = {
                "median_r": float(np.median(rs)), "min_r": float(min(rs)),
                "max_r": float(max(rs)), "median_p": float(np.median(ps)),
                "median_rho": float(np.median(rhos)),
                "n_sig": hit, "n_draws": len(ps)}
        print()

    tot = sum(v["n_draws"] for v in out.values())
    hits = sum(v["n_sig"] for v in out.values())
    print(f"{hits} of {tot} draw-level tests significant "
          f"({100*hits/tot:.0f}%; chance is 5%)")
    json.dump({"n_cond": N_COND, "n_draws": N_DRAW, "mice": mice,
               "results": out}, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
