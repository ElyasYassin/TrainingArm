"""
seed_rgr_control.py
===================
Is the 20-seed R2_skew result about rotation, or about fit quality?

seed_correlation.py established the headline: across 20 independently trained
networks the M1 correlation on R2_skew is graded by recurrence (GRU + linear
+0.38, vanilla RNN +0.22, feedforward +0.12, all significant). But R2_skew
tracks R2_full at r ~ 0.99 -- it largely measures "does ANY linear dynamical
model fit" rather than "is the flow rotational".

capacity_m1_corr.py already ran this control on the accuracy ladder and the
answer there was unfavourable: the trend was as strong or stronger in R2_full,
and mostly vanished in RGR = R2_skew / R2_full. This script applies the same
control to the seed sweep, which is where the published claim comes from.

Reads traj_seeds.pkl (already built by seed_correlation.py), so no hidden state
is recomputed and the draws match that analysis exactly.

Read it as:
    trend in R2_skew AND R2_full, not RGR   -> fit quality, claim does not hold
    trend in R2_skew AND RGR, not R2_full   -> genuinely rotational
    trend in all three                      -> ambiguous, needs partialling

Outputs:
    seed_rgr_control.json

Run:  cd scripts/mouse_data && conda run -n myosuite python seed_rgr_control.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear"), ("rnn", "GRU + MLP head"),
        ("pure_rnn", "vanilla RNN"), ("mlp", "feedforward")]
METRICS = [("r2_skew", "R2_skew"), ("rgr", "RGR"), ("r2_full", "R2_full")]
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
R2_FULL_FLOOR = 0.01
OUT = HERE / "seed_rgr_control.json"
dropped = {"n": 0, "total": 0}


def metrics_of(r):
    out = {"r2_skew": float(r["r2_skew"]), "r2_full": float(r["r2_full"])}
    rf = out["r2_full"]
    usable = np.isfinite(rf) and rf > R2_FULL_FLOOR
    out["rgr"] = out["r2_skew"] / rf if usable else float("nan")
    dropped["total"] += 1
    if not usable:
        dropped["n"] += 1
    return out


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in sd.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    mice = sorted(pool, key=int)
    keys = [f"{t}|{s}" for t, _ in ARCH for s in SEEDS]
    print(f"{len(mice)} mice, {N_DRAW} draws, {len(keys)} seed models\n")

    rng = np.random.default_rng(DRAW_SEED)
    acc = {f"{mk}|{k}": [] for mk, _ in METRICS for k in keys}
    for d in range(N_DRAW):
        vals = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            r = analyse_data({i: al[m][x]["m1_new"] for i, x in enumerate(take)},
                             TIMES)
            if r is None:
                continue
            rec = {"m1": metrics_of(r)}
            ok = True
            for k in keys:
                rr = analyse_data({i: sd[m][x][k] for i, x in enumerate(take)},
                                  TIMES)
                if rr is None:
                    ok = False
                    break
                rec[k] = metrics_of(rr)
            if ok:
                vals[m] = rec
        ms = list(vals)
        if len(ms) < 3:
            continue
        for mk, _ in METRICS:
            y = np.array([vals[m]["m1"][mk] for m in ms])
            for k in keys:
                x = np.array([vals[m][k][mk] for m in ms])
                good = np.isfinite(x) & np.isfinite(y)
                if good.sum() >= 3:
                    acc[f"{mk}|{k}"].append(float(pearsonr(x[good], y[good])[0]))
        if (d + 1) % 5 == 0:
            print(f"  draw {d + 1}/{N_DRAW}")

    print(f"\nRGR denominator unusable: {dropped['n']}/{dropped['total']}")

    out = {}
    print(f"\n{'='*84}")
    print("one-sample test on per-seed medians (n = 20 trained networks)")
    print(f"{'='*84}")
    print(f"  {'metric':10s}{'architecture':16s}{'mean r':>9}{'sd':>7}"
          f"{'t-p':>9}{'wilcox-p':>10}{'+ve':>7}")
    for mk, mlab in METRICS:
        for tag, lab in ARCH:
            meds = np.array([np.median(acc[f"{mk}|{tag}|{s}"])
                             for s in SEEDS if acc.get(f"{mk}|{tag}|{s}")])
            meds = meds[np.isfinite(meds)]
            if meds.size < 3:
                continue
            t, p = ttest_1samp(meds, 0.0)
            try:
                wp = wilcoxon(meds).pvalue
            except ValueError:
                wp = float("nan")
            out[f"{mlab}|{lab}"] = {
                "mean": float(meds.mean()), "sd": float(meds.std(ddof=1)),
                "p": float(p), "wilcoxon_p": float(wp),
                "n": int(meds.size), "n_pos": int((meds > 0).sum())}
            star = " *" if p < 0.05 else ""
            print(f"  {mlab:10s}{lab:16s}{meds.mean():+9.3f}"
                  f"{meds.std(ddof=1):7.3f}{p:9.4f}{wp:10.4f}"
                  f"{int((meds > 0).sum()):4d}/{meds.size}{star}")
        print()

    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")

    # ---- the verdict, stated explicitly -----------------------------------
    print(f"\n{'='*84}\nVERDICT\n{'='*84}")
    for tag, lab in ARCH:
        sk = out.get(f"R2_skew|{lab}"); rg = out.get(f"RGR|{lab}")
        rf = out.get(f"R2_full|{lab}")
        if not (sk and rg and rf):
            continue
        parts = []
        parts.append(f"R2_skew {sk['mean']:+.2f}"
                     + ("*" if sk["p"] < .05 else " "))
        parts.append(f"R2_full {rf['mean']:+.2f}"
                     + ("*" if rf["p"] < .05 else " "))
        parts.append(f"RGR {rg['mean']:+.2f}"
                     + ("*" if rg["p"] < .05 else " "))
        rgr_pos = rg["p"] < .05 and rg["mean"] > 0
        rgr_neg = rg["p"] < .05 and rg["mean"] < 0
        full_pos = rf["p"] < .05 and rf["mean"] > 0
        if rgr_pos:
            verdict = "SURVIVES - rotational component positive on its own"
        elif full_pos and rgr_neg:
            verdict = "FIT QUALITY - R2_full carries it, RGR goes negative"
        elif full_pos:
            verdict = "FIT QUALITY - R2_full carries it, RGR not positive"
        else:
            verdict = "R2_skew only; neither component significant"
        print(f"  {lab:16s} " + "   ".join(parts) + f"   -> {verdict}")


if __name__ == "__main__":
    main()
