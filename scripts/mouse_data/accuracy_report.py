"""
accuracy_report.py
==================
Interpretable accuracy for the v2 networks on the held-out test reaches, plus
the baselines that say whether the numbers mean anything.

MSE on activations in [0,1] is hard to read. Reported here instead:

    RMSE          typical error in activation units, and as a % of the range
    R^2           fraction of target variance explained
    r             correlation between predicted and actual activation
    per-muscle    the same, per muscle, since a few muscles may dominate

Two baselines, because the task has a single reach direction and the reaches are
stereotyped -- a model can look accurate simply by reproducing the average reach:

    global mean       predict the mean activation of each muscle.  R^2 = 0 by
                      construction; the floor.
    mean trajectory   predict the average activation TRACE over training
                      reaches, per muscle per timestep. This captures everything
                      stereotyped about the task. What the network adds beyond
                      this is the reach-specific part, and that is what the
                      hidden states are supposed to be encoding.

Run:  cd scripts/mouse_data && conda run -n myosuite python accuracy_report.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from arch_common import (
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)

HERE = Path(__file__).parent
MODELS = [("rnn", MuscleRNN, "RNN (GRU+MLP)"), ("gru_linear", MuscleGRULinear, "GRU+linear"),
          ("pure_rnn", MusclePureRNN, "pure RNN"), ("mlp", MuscleMLP, "MLP")]
OUT = HERE / "accuracy_report.json"


def stats(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    mse = float(np.mean((pred - true) ** 2))
    ss_res = np.sum((pred - true) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot)
    r = float(np.corrcoef(pred.ravel(), true.ravel())[0, 1])
    # per-muscle, over the flattened (reach, time) axis
    P = pred.reshape(-1, pred.shape[-1])
    T = true.reshape(-1, true.shape[-1])
    per = []
    for j in range(T.shape[1]):
        sst = np.sum((T[:, j] - T[:, j].mean()) ** 2)
        if sst > 1e-12:
            per.append(1 - np.sum((P[:, j] - T[:, j]) ** 2) / sst)
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2, "r": r,
            "r2_per_muscle_median": float(np.median(per)),
            "r2_per_muscle_min": float(np.min(per)),
            "r2_per_muscle_max": float(np.max(per))}


def main():
    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in by_mouse.values() for g, v in d.items()}

    def part(name):
        gids = [g for g in meta["split"][name] if g in look]
        X = np.stack([scaler.transform(look[g][0]).astype(np.float32) for g in gids])
        y = np.stack([look[g][1] for g in gids])
        return X, y

    Xtr, ytr = part("train")
    Xte, yte = part("test")
    print(f"test set: {len(yte)} reaches x {yte.shape[1]} timesteps x "
          f"{yte.shape[2]} muscles")
    print(f"target activations: mean {yte.mean():.3f}, sd {yte.std():.3f}, "
          f"range {yte.min():.3f}-{yte.max():.3f}\n")

    res = {}

    # ---- baselines ---------------------------------------------------------
    gm = np.broadcast_to(ytr.mean(axis=(0, 1)), yte.shape)
    res["baseline: global mean"] = stats(gm, yte)
    mt = np.broadcast_to(ytr.mean(axis=0), yte.shape)     # mean trajectory
    res["baseline: mean trajectory"] = stats(mt, yte)

    # ---- models ------------------------------------------------------------
    in_sz, out_sz = Xtr.shape[-1], ytr.shape[-1]
    for tag, cls, lab in MODELS:
        m = cls(in_sz, out_sz).to(DEVICE)
        m.load_state_dict(torch.load(HERE / f"arch_{tag}_v2.pt",
                                     map_location=DEVICE, weights_only=True))
        m.eval()
        with torch.no_grad():
            xb = torch.from_numpy(Xte).to(DEVICE)
            pred = (m(xb) if tag != "mlp"
                    else m(xb.reshape(-1, in_sz)).reshape(yte.shape)
                    ).cpu().numpy()
        res[lab] = stats(pred, yte)

    print(f"  {'':26s}{'RMSE':>8}{'% range':>9}{'R²':>8}{'r':>7}"
          f"{'R² per muscle (med)':>21}")
    print("  " + "-" * 79)
    for k, v in res.items():
        print(f"  {k:26s}{v['rmse']:8.4f}{100*v['rmse']:8.1f}%{v['r2']:8.3f}"
              f"{v['r']:7.3f}{v['r2_per_muscle_median']:21.3f}")

    mt_r2 = res["baseline: mean trajectory"]["r2"]
    print()
    print("how much each model adds over the stereotyped average reach:")
    for _, _, lab in MODELS:
        gain = res[lab]["r2"] - mt_r2
        share = gain / (1 - mt_r2) if mt_r2 < 1 else float("nan")
        print(f"  {lab:16s} R² {res[lab]['r2']:.3f} vs {mt_r2:.3f}  "
              f"-> closes {100*share:5.1f}% of the remaining variance")

    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
