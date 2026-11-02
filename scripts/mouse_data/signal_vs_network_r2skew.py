"""
signal_vs_network_r2skew.py
===========================
Where does the M1<->network R2_skew correlation come from?

Two readings of the result:

  A  INHERITED.  The networks are a function of the kinematics. If M1's R2_skew
     is driven by properties of the behaviour on those reaches, and the network's
     is too, the correlation appears without the network computing anything
     M1-like. The prediction: the raw INPUT (proprioceptive feedback) and the raw
     OUTPUT (muscle activations) should correlate with M1 about as strongly as
     the hidden states do.

  B  PRODUCED.  Recurrence builds a representation whose rotational structure
     tracks M1 beyond what the signals it is computed from already do. The
     prediction: the hidden states correlate with M1 more than feedback or
     muscle do.

The 20-seed result already hints at B -- recurrent architectures reach +0.22 to
+0.38 while the feedforward one, seeing the identical input, reaches only +0.12.
This puts the raw signals on the same axis so the comparison is direct.

Method matches seed_correlation.py exactly: matched reaches (same trials for
every system), N_DRAW draws, and for the networks a per-seed median so the
network numbers are the population value rather than one run's.

Outputs:
    signal_vs_network_r2skew.json

Run:  cd scripts/mouse_data && conda run -n myosuite python signal_vs_network_r2skew.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRUlin"), ("rnn", "RNN"),
        ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
SIGNALS = [("feedback", "FEEDBACK (input)"), ("muscle", "MUSCLE (output)")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("antisym", "Antisymmetry")]
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
OUT = HERE / "signal_vs_network_r2skew.json"


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sig = pickle.load(open(HERE / "traj_signals.pkl", "rb"))
    seed_traj = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    pool = {}
    for m in al:
        g = [x for x in sorted(al[m])
             if x in keep and x in sig.get(m, {}) and x in seed_traj.get(m, {})]
        if len(g) >= 3:
            pool[m] = g
    mice = sorted(pool, key=int)
    net_keys = [f"{t}|{s}" for t, _ in ARCH for s in SEEDS]
    print(f"{len(mice)} mice, {N_DRAW} draws, "
          f"{len(SIGNALS)} raw signals + {len(net_keys)} network instances\n")

    rng = np.random.default_rng(DRAW_SEED)
    acc = {f"{mk}|{k}": [] for mk, _ in METRICS
           for k in [s for s, _ in SIGNALS] + net_keys}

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
            for s, _ in SIGNALS:
                rr = analyse_data({i: sig[m][x][s] for i, x in enumerate(take)},
                                  TIMES)
                if rr is None:
                    ok = False
                    break
                rec[s] = {mk: float(rr[mk]) for mk, _ in METRICS}
            for k in net_keys:
                if not ok:
                    break
                rr = analyse_data({i: seed_traj[m][x][k] for i, x in enumerate(take)},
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
            for k in [s for s, _ in SIGNALS] + net_keys:
                x = np.array([vals[m][k][mk] for m in ms])
                good = np.isfinite(x) & np.isfinite(y)
                if good.sum() >= 3:
                    acc[f"{mk}|{k}"].append(float(pearsonr(x[good], y[good])[0]))
        if (d + 1) % 5 == 0:
            print(f"  draw {d + 1}/{N_DRAW}")

    out = {}
    for mk, mlab in METRICS:
        print(f"\n{'='*76}\nM1 vs ... — {mlab}\n{'='*76}")
        print(f"  {'signal / architecture':26s}{'mean r':>9}{'sd':>7}"
              f"{'p':>9}{'n':>6}")
        # raw signals: one value per draw, so the spread is the draw spread
        for s, slab in SIGNALS:
            v = np.array(acc[f"{mk}|{s}"])
            t, p = ttest_1samp(v, 0.0)
            out[f"{mlab}|{slab}"] = {"mean": float(v.mean()),
                                     "sd": float(v.std(ddof=1)),
                                     "p": float(p), "n": int(v.size),
                                     "kind": "signal"}
            print(f"  {slab:26s}{v.mean():+9.2f}{v.std(ddof=1):7.2f}"
                  f"{p:9.4f}{v.size:6d}   (over draws)")
        print()
        # networks: per-seed medians, so the spread is across trained networks
        for tag, lab in ARCH:
            meds = np.array([np.median(acc[f"{mk}|{tag}|{s}"])
                             for s in SEEDS if acc.get(f"{mk}|{tag}|{s}")])
            t, p = ttest_1samp(meds, 0.0)
            out[f"{mlab}|{lab}"] = {"mean": float(meds.mean()),
                                    "sd": float(meds.std(ddof=1)),
                                    "p": float(p), "n": int(meds.size),
                                    "kind": "network"}
            star = " *" if p < 0.05 else ""
            print(f"  {lab:26s}{meds.mean():+9.2f}{meds.std(ddof=1):7.2f}"
                  f"{p:9.4f}{meds.size:6d}   (over seeds){star}")

    print(f"\n{'='*76}")
    print("reading: if the networks merely inherit the correlation from the")
    print("signals they map between, FEEDBACK and MUSCLE should match the")
    print("hidden states. If recurrence produces it, the hidden states exceed")
    print("both, and the feedforward network should sit between them.")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
