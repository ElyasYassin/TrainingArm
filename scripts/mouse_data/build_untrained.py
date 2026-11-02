"""
build_untrained.py
==================
Hidden states of UNTRAINED networks -- the random-weight baseline.

Every rotation result so far compares M1 to a network that was trained to map
kinematics to muscles. That leaves open how much of the network's rotation (and
of whatever it shares with M1) comes from training at all, versus from simply
pushing a smooth reach through a random recurrent or feedforward map.

For each architecture and each of the 20 seeds, the model is built exactly as
arch_seeds.py builds it -- torch.manual_seed(seed), then cls(in, out) -- and
never trained. So untrained seed s IS trained seed s at epoch 0: the two are
paired by initial weights, and the only difference between them is training.

Inputs are the same scaled kinematics, hidden states are read the same way
(hidden_states()) and resampled the same way as for traj_seeds.pkl.

The full hidden-state pickle would be ~1.6 GB (the size of traj_seeds.pkl), so
this script does NOT store trajectories. It computes the per-reach metrics
(reach_all_metrics.reach_metrics) in memory on the reach set best_seed_null.py
uses -- the reach_all_metrics.json mice, v2-kept reaches present in the aligned
M1 and kinematics pickles -- and writes them in best_seed_null.py's cache
format, which is all best_seed_null.py --set untrained and untrained_compare.py
read.

Also reports each untrained network's test MSE next to its trained partner's,
to confirm the baseline really cannot do the task.

Outputs:
    best_seed_points_untrained.pkl   {(mouse, tag, seed): {metric: (n_reach,)}}
    untrained_mse.json

Run:  cd scripts/mouse_data && conda run -n myosuite python build_untrained.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import (                                   # noqa: E402
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_rotation_corr import resample                     # noqa: E402
from reach_all_metrics import METRICS, reach_metrics        # noqa: E402
from reach_quality import keep_gids                         # noqa: E402

SEEDINFO = json.load(open(HERE / "arch_seeds.json"))
SEEDS = SEEDINFO["seeds"]
ARCHS = [("rnn", MuscleRNN), ("gru_linear", MuscleGRULinear),
         ("pure_rnn", MusclePureRNN), ("mlp", MuscleMLP)]
OUT = HERE / "best_seed_points_untrained.pkl"
MSE_OUT = HERE / "untrained_mse.json"


def main():
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    any_r = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_r[0].shape[1], any_r[1].shape[1]

    nets = {}
    for tag, cls in ARCHS:
        for s in SEEDS:
            torch.manual_seed(s)          # same init as arch_seeds.py, no training
            np.random.seed(s)
            m = cls(in_sz, out_sz).to(DEVICE)
            m.eval()
            nets[f"{tag}|{s}"] = m
    print(f"built {len(nets)} untrained networks")

    # test MSE, untrained vs trained partner (same split as arch_seeds.py)
    meta = json.load(open(HERE / "arch_train_v2.json"))
    look = {g: v for d in by_mouse.values() for g, v in d.items()}
    test = [g for g in meta["split"]["test"] if g in look]
    X = torch.from_numpy(np.stack([scaler.transform(look[g][0]).astype(np.float32)
                                   for g in test])).to(DEVICE)
    y = torch.from_numpy(np.stack([look[g][1] for g in test]).astype(np.float32)).to(DEVICE)
    mse = {}
    with torch.no_grad():
        for k, n in nets.items():
            tag, s = k.split("|")
            pred = n(X) if tag != "mlp" else n(X.reshape(-1, X.shape[-1])).reshape(y.shape)
            mse[k] = {"untrained": float(((pred - y) ** 2).mean()),
                      "trained": SEEDINFO["results"][tag][s]["test"]}
    print(f"\n  {'arch':11s}{'untrained MSE':>15}{'trained MSE':>14}   (median over seeds)")
    for tag, _ in ARCHS:
        u = np.median([mse[f"{tag}|{s}"]["untrained"] for s in SEEDS])
        t = np.median([mse[f"{tag}|{s}"]["trained"] for s in SEEDS])
        print(f"  {tag:11s}{u:15.5f}{t:14.5f}")
    json.dump(mse, MSE_OUT.open("w"), indent=1)

    # per-reach metrics on best_seed_null.py's reach set, same gid order
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    pts = {}
    for mouse in sorted(ref, key=int):
        d = by_mouse[mouse]
        gids = sorted(g for g in d if g in keep and g in al.get(mouse, {})
                      and g in wk.get(mouse, {}))
        assert len(gids) == len(ref[mouse]["m1"]["circ"]), f"gid mismatch M{mouse}"
        vals = {k: [] for k in nets}
        for gid in gids:
            xt = torch.from_numpy(
                scaler.transform(d[gid][0]).astype(np.float32)).unsqueeze(0).to(DEVICE)
            for k, n in nets.items():
                vals[k].append(reach_metrics(resample(n.hidden_states(xt).cpu().numpy())))
        for k, vs in vals.items():
            tag, s = k.split("|")
            pts[(mouse, tag, int(s))] = {mk: np.array([v[mk] for v in vs], float)
                                         for mk, _ in METRICS}
        print(f"   M{mouse}: {len(gids)} reaches")
    pickle.dump(pts, OUT.open("wb"))
    print(f"\nwrote {OUT.name}, {MSE_OUT.name}")


if __name__ == "__main__":
    main()
