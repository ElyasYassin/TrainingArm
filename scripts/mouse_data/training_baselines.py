"""
training_baselines.py
=====================
How well did the networks learn kinematics -> muscles, and did the task ever
REQUIRE internal dynamics?

Same fixed v2 split as arch_seeds.py (train/val/test by reach), same scaled
inputs, same muscle targets. Test-set R^2 (1 - MSE / variance of the targets
around the training mean, pooled over muscles and time) for:

  mean          predict the training-set mean muscle activity at every step
  time-mean     predict the training-set mean muscle TIME COURSE (ignores input)
  linear        per-timestep ridge regression, kinematics -> muscles (no memory)
  linear+lags   ridge on the current and previous LAGS steps (finite memory)
  MLP / RNN / GRUlin / pureRNN   the 20 trained seeds (median, min-max)

Also each network's TRAIN R^2 (under/over-fitting) and the per-muscle test R^2
spread for the best architecture.

Reading it:
  - networks >> linear      : the map is nonlinear; the nets learned it
  - linear ~ networks       : the task is close to a static linear readout, so
                              nothing in it requires rotational dynamics
  - RNN ~ MLP ~ linear+lags : memory adds little; recurrence is not exercised

Outputs:
    training_baselines.json

Run:  cd scripts/mouse_data && conda run -n myosuite python training_baselines.py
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

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE      # noqa: E402
from fixed_m1_compare import ARCHS, SEEDS                               # noqa: E402

LAGS, RIDGE = 10, 1e-2
OUT = HERE / "training_baselines.json"


def r2(pred, y, mu):
    return 1 - float(np.mean((pred - y) ** 2) / np.mean((y - mu) ** 2))


def lagged(X, L):
    """(n, T, F) -> (n, T, F*(L+1)) with zero-padded past steps."""
    cols = [X]
    for k in range(1, L + 1):
        Xk = np.zeros_like(X)
        Xk[:, k:] = X[:, :-k]
        cols.append(Xk)
    return np.concatenate(cols, -1)


def ridge_fit(X, Y, lam):
    Xb = np.column_stack([X, np.ones(len(X))])
    A = Xb.T @ Xb + lam * len(X) * np.eye(Xb.shape[1])
    A[-1, -1] -= lam * len(X)
    return np.linalg.solve(A, Xb.T @ Y)


def ridge_pred(W, X):
    return np.column_stack([X, np.ones(len(X))]) @ W


def main():
    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in bm.values() for g, v in d.items()}
    P = {}
    for name in ("train", "val", "test"):
        gids = [g for g in meta["split"][name] if g in look]
        P[name] = (np.stack([scaler.transform(look[g][0]).astype(np.float32) for g in gids]),
                   np.stack([look[g][1] for g in gids]).astype(np.float32))
    Xtr, Ytr = P["train"]
    Xte, Yte = P["test"]
    n, T, F = Xtr.shape
    Mo = Ytr.shape[-1]
    mu = Ytr.reshape(-1, Mo).mean(0)
    print(f"train {n} / test {len(Xte)} reaches · T={T} · {F} inputs · {Mo} muscles\n")
    res = {}

    res["mean"] = r2(np.broadcast_to(mu, Yte.shape), Yte, mu)
    res["time-mean"] = r2(np.broadcast_to(Ytr.mean(0), Yte.shape), Yte, mu)
    W = ridge_fit(Xtr.reshape(-1, F), Ytr.reshape(-1, Mo), RIDGE)
    res["linear"] = r2(ridge_pred(W, Xte.reshape(-1, F)).reshape(Yte.shape), Yte, mu)
    Ltr, Lte = lagged(Xtr, LAGS), lagged(Xte, LAGS)
    W = ridge_fit(Ltr.reshape(-1, Ltr.shape[-1]), Ytr.reshape(-1, Mo), RIDGE)
    res[f"linear+{LAGS}lags"] = r2(ridge_pred(W, Lte.reshape(-1, Lte.shape[-1]))
                                   .reshape(Yte.shape), Yte, mu)
    # linear + lags + time-mean (input-independent template) as a stronger linear model
    tm = Ytr.mean(0)
    W = ridge_fit(Ltr.reshape(-1, Ltr.shape[-1]), (Ytr - tm).reshape(-1, Mo), RIDGE)
    res[f"time-mean+linear+{LAGS}lags"] = r2(
        ridge_pred(W, Lte.reshape(-1, Lte.shape[-1])).reshape(Yte.shape) + tm, Yte, mu)

    tXtr, tYtr = torch.from_numpy(Xtr).to(DEVICE), Ytr
    tXte = torch.from_numpy(Xte).to(DEVICE)
    per_muscle = {}
    for tag, cls, lab, _ in ARCHS:
        te, tr = [], []
        for s in SEEDS:
            m = cls(F, Mo).to(DEVICE)
            m.load_state_dict(torch.load(HERE / f"arch_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            m.eval()
            with torch.no_grad():
                f = ((lambda X: m(X)) if tag != "mlp" else
                     (lambda X: m(X.reshape(-1, F)).reshape(X.shape[0], T, Mo)))
                pte, ptr = f(tXte).cpu().numpy(), f(tXtr).cpu().numpy()
            te.append(r2(pte, Yte, mu))
            tr.append(r2(ptr, tYtr, mu))
            if s == SEEDS[0]:
                per_muscle[tag] = [1 - float(np.mean((pte[..., j] - Yte[..., j]) ** 2)
                                             / max(np.var(Yte[..., j]), 1e-12))
                                   for j in range(Mo)]
        res[lab] = {"test_median": float(np.median(te)), "test_min": float(np.min(te)),
                    "test_max": float(np.max(te)), "train_median": float(np.median(tr))}

    print(f"{'model':28s}{'test R2':>9}{'':>16}{'train R2':>10}")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:28s}{v['test_median']:>9.3f}   [{v['test_min']:.3f}-{v['test_max']:.3f}]"
                  f"{v['train_median']:>10.3f}")
        else:
            print(f"{k:28s}{v:>9.3f}")
    for tag, vals in per_muscle.items():
        v = np.array(vals)
        print(f"\nper-muscle test R2, {tag} seed {SEEDS[0]}: median {np.median(v):.2f}, "
              f"10-90% [{np.percentile(v, 10):.2f}, {np.percentile(v, 90):.2f}], "
              f"{int((v < 0.3).sum())}/{len(v)} muscles below 0.3")
    res["per_muscle"] = per_muscle
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
