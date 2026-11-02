"""
seed_correlation.py
===================
Is the M1<->network correlation a property of the architecture, or of the
particular weights one training run happened to land on?

The seed sweep established that five seeds per architecture reach essentially
the same accuracy -- test MSE spreads of 1-5%. If a correlation is a real
property of the architecture, it should be similar across those five. If it
swings, then the candidate cells (R2_skew vs the pure RNN, Circulation vs
GRU+linear) are draws in weight space and there is nothing to report.

Method: matched reaches, as in draw_robustness.py -- the SAME trials for M1 and
every network, no per-system rotationality selection, repeated over N_DRAW
draws. Run separately for each of the 5 seeds of each of the 4 architectures.

Outputs:
    traj_seeds.pkl          hidden states for all 20 seed models
    seed_correlation.json

Run:  cd scripts/mouse_data && conda run -n myosuite python seed_correlation.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import (                                   # noqa: E402
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_rotation_corr import resample, TIMES              # noqa: E402
from reach_quality import keep_gids                         # noqa: E402
from rotation_metrics import analyse_data                   # noqa: E402

import json as _json
SEEDS = _json.load(open(Path(__file__).parent / "arch_seeds.json"))["seeds"]
ARCHS = [("rnn", MuscleRNN, "RNN"), ("gru_linear", MuscleGRULinear, "GRUlin"),
         ("pure_rnn", MusclePureRNN, "pureRNN"), ("mlp", MuscleMLP, "MLP")]
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
R_CRIT = 0.7067
OUT = HERE / "seed_correlation.json"


def build():
    cache = HERE / "traj_seeds.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    any_r = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_r[0].shape[1], any_r[1].shape[1]
    nets = {}
    for tag, cls, _ in ARCHS:
        for s in SEEDS:
            p = HERE / f"arch_{tag}_seed{s}.pt"
            if not p.exists():
                continue
            m = cls(in_sz, out_sz).to(DEVICE)
            m.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
            m.eval()
            nets[f"{tag}|{s}"] = m
    print(f"loaded {len(nets)} seed models")
    traj = {}
    for mouse, d in by_mouse.items():
        for gid, v in d.items():
            xt = torch.from_numpy(
                scaler.transform(v[0]).astype(np.float32)).unsqueeze(0).to(DEVICE)
            traj.setdefault(mouse, {})[gid] = {
                k: resample(n.hidden_states(xt).cpu().numpy())
                for k, n in nets.items()}
    pickle.dump(traj, cache.open("wb"))
    print(f"wrote traj_seeds.pkl")
    return traj


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = build()
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in sd.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    mice = sorted(pool, key=int)
    keys = [f"{t}|{s}" for t, _, _ in ARCHS for s in SEEDS]
    print(f"{len(mice)} mice, {N_DRAW} draws of {N_COND} reaches, "
          f"{len(keys)} seed models\n")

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
            rec = {"m1": {mk: float(r[mk]) for mk, _ in METRICS}}
            ok = True
            for k in keys:
                rr = analyse_data({i: sd[m][x][k] for i, x in enumerate(take)},
                                  TIMES)
                if rr is None:
                    ok = False
                    break
                rec[k] = {mk: float(rr[mk]) for mk, _ in METRICS}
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
        if (d + 1) % 10 == 0:
            print(f"  draw {d + 1}/{N_DRAW}")

    out = {}
    print(f"\n{'='*88}")
    print(f"median r per seed — matched reaches, {N_DRAW} draws each")
    print(f"{'='*88}")
    print(f"  {'metric':13s}{'arch':9s}" + "".join(f"{'s' + str(s):>9}" for s in SEEDS)
          + f"{'range':>10}{'sign':>7}")
    for mk, mlab in METRICS:
        for tag, _, lab in ARCHS:
            meds = []
            for s in SEEDS:
                v = acc.get(f"{mk}|{tag}|{s}", [])
                meds.append(float(np.median(v)) if v else np.nan)
            rng_ = np.nanmax(meds) - np.nanmin(meds)
            same = "same" if np.nanmin(meds) * np.nanmax(meds) > 0 else "FLIPS"
            out[f"{mlab}|{lab}"] = {"medians": meds, "range": float(rng_),
                                    "sign": same}
            print(f"  {mlab:13s}{lab:9s}"
                  + "".join(f"{m:+9.2f}" for m in meds)
                  + f"{rng_:10.2f}{same:>7}")
        print()

    print("=" * 88)
    print("the two candidate cells, in detail")
    for mk, mlab, tag, lab in (("r2_skew", "R2_skew", "pure_rnn", "pureRNN"),
                               ("circ", "Circulation", "gru_linear", "GRUlin"),
                               ("r2_skew", "R2_skew", "gru_linear", "GRUlin")):
        print(f"\n  {mlab} vs {lab}")
        for s in SEEDS:
            v = np.array(acc.get(f"{mk}|{tag}|{s}", []))
            if not v.size:
                continue
            print(f"    seed {s:>5}: median {np.median(v):+.2f}  "
                  f"[{np.percentile(v,5):+.2f},{np.percentile(v,95):+.2f}]  "
                  f"{100*np.mean(v>0):3.0f}% positive  "
                  f"{100*np.mean(np.abs(v)>R_CRIT):3.0f}% significant")

    # ---- the well-posed test: across the population of trained networks ----
    from scipy.stats import ttest_1samp, wilcoxon
    print()
    print("=" * 88)
    print("one-sample test on the per-seed medians: does the AVERAGE trained")
    print(f"network correlate with M1?  (n = {len(SEEDS)} seeds, fixed 8 mice)")
    print(f"{'='*88}")
    print(f"  {'metric':13s}{'arch':9s}{'mean r':>9}{'sd':>8}{'t':>8}"
          f"{'p':>9}{'signed-rank p':>15}{'+ve seeds':>11}")
    tests = {}
    for mk, mlab in METRICS:
        for tag, _, lab in ARCHS:
            meds = np.array([np.median(acc[f"{mk}|{tag}|{s}"])
                             for s in SEEDS if acc.get(f"{mk}|{tag}|{s}")])
            if meds.size < 3:
                continue
            t, p = ttest_1samp(meds, 0.0)
            try:
                _, pw = wilcoxon(meds)
            except Exception:
                pw = float("nan")
            npos = int((meds > 0).sum())
            tests[f"{mlab}|{lab}"] = {"mean": float(meds.mean()),
                                      "sd": float(meds.std(ddof=1)),
                                      "t": float(t), "p": float(p),
                                      "wilcoxon_p": float(pw),
                                      "n_pos": npos, "n": int(meds.size)}
            star = " *" if p < 0.05 else ""
            print(f"  {mlab:13s}{lab:9s}{meds.mean():+9.2f}{meds.std(ddof=1):8.2f}"
                  f"{t:8.2f}{p:9.4f}{pw:15.4f}{npos:>7}/{meds.size}{star}")
        print()
    print("NOTE: this tests the population of trained networks, holding the 8 mice")
    print("fixed. It cannot speak to whether the effect generalises to new animals.")
    out["_across_seed_tests"] = tests

    json.dump({"seeds": SEEDS, "n_draws": N_DRAW, "results": out},
              open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
