"""
cv_v2_train.py
==============
Retrain every condition x architecture on v2-KEPT reaches only, with proper
held-out evaluation.

Reaches: the v2 reach-quality screen (keep_gids("v2")) applied to the 409
simulated reaches -> 213 reaches, 8 mice. The 203 reaches of the 6 analysed
mice are the evaluation set for every M1 comparison.

Cross-validation: K_FOLD folds stratified within each mouse (cv_oof.folds_by_mouse
on the v2 reaches). Per fold: train on the other folds (VAL_FRAC of them held
out for early stopping), evaluate on the held-out fold. The kinematics scaler
is refit on each fold's training reaches. Every evaluated reach therefore gets
its hidden states from a network that never trained on it.

Conditions and architectures as before (kin, fb25only, fb50only, cue); same
training recipe as cv_oof.train_one (Adam 1e-3, batch 16, LR plateau, early
stopping). Init = torch.manual_seed(seed) then cls(...), so untrained network
s is exactly trained network s's starting point.

Stored per (cond, arch, seed, fold): held-out test MSE / R2, and per held-out
reach the hidden states resampled to 50 points (float16).

Resumable: cv_v2_state.pkl (metrics) + cv_v2_hidden/ (one .npz per model).
Run:    cd scripts/mouse_data && conda run -n myosuite python cv_v2_train.py [--n-seeds 5] [--conds ...]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cv_oof import folds_by_mouse, hidden, train_one, CLS, VAL_FRAC   # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_cue_train import cue_inputs, delayed_only_inputs, PREP       # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402

K_FOLD = 5
SEEDS_ALL = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCHS = {"kin": ["rnn", "gru_linear", "pure_rnn", "mlp"],
         "fb25only": ["rnn", "gru_linear", "pure_rnn", "mlp"],
         "fb50only": ["rnn", "gru_linear", "pure_rnn", "mlp"],
         "cue": ["rnn", "gru_linear", "pure_rnn"]}
STATE = HERE / "cv_v2_state.pkl"
HDIR = HERE / "cv_v2_hidden"


def inputs(cond, X):
    if cond == "kin":
        return X, 0
    if cond.endswith("only"):
        return delayed_only_inputs(X, int(cond[2:-4])), PREP
    return cue_inputs(X), PREP


def load_v2():
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    keep = keep_gids("v2", exclude=False)      # folds were built with M159 in
    mouse_of = {g: m for m, d in bm.items() for g in d if g in keep}
    gids = sorted(mouse_of)
    Xraw = [bm[mouse_of[g]][g][0] for g in gids]
    Y = np.stack([bm[mouse_of[g]][g][1] for g in gids]).astype(np.float32)
    return gids, mouse_of, Xraw, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--conds", default=",".join(ARCHS))
    a = ap.parse_args()
    seeds = SEEDS_ALL[:a.n_seeds]
    HDIR.mkdir(exist_ok=True)

    gids, mouse_of, Xraw, Y = load_v2()
    fold = folds_by_mouse(mouse_of, K_FOLD)
    fidx = np.array([fold[g] for g in gids])
    by_m = {}
    for g in gids:
        by_m[mouse_of[g]] = by_m.get(mouse_of[g], 0) + 1
    print(f"v2 reaches: {len(gids)} over {len(by_m)} mice {dict(sorted(by_m.items(), key=lambda x: int(x[0])))}"
          f" Â· {K_FOLD} folds Â· seeds {seeds} Â· {DEVICE}", flush=True)

    # fold-specific scalers (fit on that fold's training reaches only)
    Xf = {}
    for f in range(K_FOLD):
        tr = np.where(fidx != f)[0]
        sc = StandardScaler().fit(np.concatenate([Xraw[i] for i in tr]))
        Xf[f] = np.stack([sc.transform(x).astype(np.float32) for x in Xraw])

    state = pickle.load(open(STATE, "rb")) if STATE.exists() else {}
    rng = np.random.default_rng(1)
    for cond in a.conds.split(","):
        for tag in ARCHS[cond]:
            for s in seeds:
                for f in range(K_FOLD):
                    key = (cond, tag, s, f)
                    tr_all = np.where(fidx != f)[0]
                    va = rng.choice(tr_all, int(len(tr_all) * VAL_FRAC), replace=False)
                    if key in state:
                        continue
                    t0 = time.time()
                    tr = np.setdiff1d(tr_all, va)
                    te = np.where(fidx == f)[0]
                    U, off = inputs(cond, Xf[f])
                    Ut, Yt = torch.from_numpy(U), torch.from_numpy(Y)
                    model = train_one(CLS[tag], Ut[tr], Yt[tr], Ut[va], Yt[va], s, off)
                    with torch.no_grad():
                        Ute = Ut[te].to(DEVICE)
                        pred = model(Ute)[:, off:].cpu()
                        H = hidden(model, Ute).cpu().numpy()[:, off:]
                    mse = float(((pred - Yt[te]) ** 2).mean())
                    var = float(((Yt[te] - Yt[tr].reshape(-1, Yt.shape[-1]).mean(0)) ** 2).mean())
                    np.savez_compressed(HDIR / f"{cond}_{tag}_s{s}_f{f}.npz",
                                        gids=np.array([gids[i] for i in te]),
                                        H=np.stack([resample(h) for h in H]).astype(np.float16))
                    state[key] = dict(test_mse=mse, test_r2=1 - mse / var, n_train=len(tr),
                                      n_val=len(va), n_test=len(te))
                    pickle.dump(state, open(STATE, "wb"))
                    print(f"  {cond:8s} {tag:10s} seed {s:<4} fold {f}  test R2 {1 - mse / var:.3f}"
                          f"  ({time.time() - t0:.0f}s)", flush=True)

    print("\nheld-out test R2 (mean over seeds x folds):")
    for cond in ARCHS:
        for tag in ARCHS[cond]:
            v = [state[k]["test_r2"] for k in state if k[0] == cond and k[1] == tag]
            if v:
                print(f"  {cond:8s} {tag:10s} {np.mean(v):.3f} Â± {np.std(v):.3f}  (n={len(v)})")


if __name__ == "__main__":
    main()
