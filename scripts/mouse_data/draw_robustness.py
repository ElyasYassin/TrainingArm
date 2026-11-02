"""
draw_robustness.py
==================
Settle whether the v2 correlations that were positive in all 10 draws survive
many more draws.

Method. Repeatedly pick the SAME 8 reaches per mouse for every system (no
per-system rotationality selection), recompute the metrics, correlate M1 against
each network across the 8 mice, and characterise the resulting distribution of
r. Each draw reuses one reach set across BOTH network generations, so v1 and v2
are compared on identical trials -- a paired contrast in which the only
difference is the weights.

What the distribution does and does not tell you.

  IT DOES    say how much the answer depends on the arbitrary choice of which
             reaches enter the metric. A cell whose r spans [-0.7, +0.7] across
             draws is not measuring anything.

  IT DOES NOT give a p-value. The draws resample reaches, not mice. With 8 mice
             the inferential limit is unchanged: |r| must exceed about 0.71 to
             reach p<0.05 however stable it is. Both are reported so the two
             cannot be confused.

Outputs:
    draw_robustness.json

Run:  cd scripts/mouse_data && conda run -n myosuite python draw_robustness.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

N_COND, N_DRAW, SEED = 8, 150, 0
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
MODELS = ["rnn", "gru_linear", "pure_rnn", "mlp"]
LABEL = {"rnn": "RNN", "gru_linear": "GRUlin", "pure_rnn": "pureRNN", "mlp": "MLP"}
R_CRIT_8 = 0.7067          # |r| for p=0.05 at n=8
OUT = HERE / "draw_robustness.json"


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v1x = pickle.load(open(HERE / "traj_variants.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in v2.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    mice = sorted(pool, key=int)
    print(f"{len(mice)} mice, {N_DRAW} draws of {N_COND} reaches, "
          f"identical trials for every system and both generations")
    print(f"|r| needed for p<0.05 at n={len(mice)}: {R_CRIT_8:.2f}\n")

    rng = np.random.default_rng(SEED)
    # per draw: r for every metric x model x generation
    acc = {f"{mk}|{s}|{gen}": [] for mk, _ in METRICS for s in MODELS
           for gen in ("v1", "v2")}

    for d in range(N_DRAW):
        vals = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            rec = {}
            # M1 once -- identical for both generations
            r = analyse_data({i: al[m][x]["m1_new"] for i, x in enumerate(take)},
                             TIMES)
            if r is None:
                continue
            rec["m1"] = {mk: float(r[mk]) for mk, _ in METRICS}
            ok = True
            for s in MODELS:
                src1 = al[m] if s in ("rnn", "mlp") else v1x[m]
                for gen, src in (("v1", src1), ("v2", v2[m])):
                    rr = analyse_data({i: src[x][s] for i, x in enumerate(take)},
                                      TIMES)
                    if rr is None:
                        ok = False
                        break
                    rec[f"{s}|{gen}"] = {mk: float(rr[mk]) for mk, _ in METRICS}
                if not ok:
                    break
            if ok:
                vals[m] = rec
        ms = list(vals)
        if len(ms) < 3:
            continue
        for mk, _ in METRICS:
            y = np.array([vals[m]["m1"][mk] for m in ms])
            for s in MODELS:
                for gen in ("v1", "v2"):
                    x = np.array([vals[m][f"{s}|{gen}"][mk] for m in ms])
                    good = np.isfinite(x) & np.isfinite(y)
                    if good.sum() >= 3:
                        acc[f"{mk}|{s}|{gen}"].append(
                            float(pearsonr(x[good], y[good])[0]))
        if (d + 1) % 25 == 0:
            print(f"  draw {d + 1}/{N_DRAW}")

    out = {}
    print(f"\n{'='*94}")
    print(f"distribution of r over {N_DRAW} draws — v1 vs v2, identical trials")
    print(f"{'='*94}")
    print(f"  {'metric':13s}{'model':9s}{'gen':4s}"
          f"{'median':>8}{'5th':>8}{'95th':>8}{'% > 0':>8}{'% p<.05':>9}")
    for mk, mlab in METRICS:
        for s in MODELS:
            for gen in ("v1", "v2"):
                r = np.array(acc[f"{mk}|{s}|{gen}"])
                if not r.size:
                    continue
                pos = 100 * np.mean(r > 0)
                sig = 100 * np.mean(np.abs(r) > R_CRIT_8)
                out[f"{mlab}|{LABEL[s]}|{gen}"] = {
                    "median": float(np.median(r)),
                    "p5": float(np.percentile(r, 5)),
                    "p95": float(np.percentile(r, 95)),
                    "pct_positive": float(pos), "pct_sig": float(sig),
                    "n_draws": int(r.size)}
                mark = "  <<" if (pos >= 95 or pos <= 5) and gen == "v2" else ""
                print(f"  {mlab:13s}{LABEL[s]:9s}{gen:4s}"
                      f"{np.median(r):+8.2f}{np.percentile(r,5):+8.2f}"
                      f"{np.percentile(r,95):+8.2f}{pos:7.0f}%{sig:8.0f}%{mark}")
        print()

    json.dump({"n_draws": N_DRAW, "n_cond": N_COND, "mice": mice,
               "r_crit": R_CRIT_8, "results": out}, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")
    print("\n'% > 0' is robustness to which reaches were drawn.")
    print("'% p<.05' is how often the correlation clears significance at n=8 —")
    print("a cell can be 100% positive and never significant.")


if __name__ == "__main__":
    main()
