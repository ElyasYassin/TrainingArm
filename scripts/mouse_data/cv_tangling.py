"""
cv_tangling.py
==============
Out-of-fold REACH-AVERAGED hidden trajectories, for the tangling comparison.

cv_oof.py kept per-reach metrics only. The tangling result
(tangling_compare.py / tangling_corr.py) uses each mouse's reach-averaged
trajectory, so here every analysed reach's hidden state comes from a network
that never trained on it, and the per-mouse average is built from those.

Same folds, training and early stopping as cv_oof.py (imported). Conditions:
    kin        kinematics-driven                 rnn, gru_linear, pure_rnn, mlp
    fb25only   kinematics delayed 25 ms, no cue  rnn, gru_linear, pure_rnn, mlp
    fb50only   kinematics delayed 50 ms, no cue  rnn, gru_linear, pure_rnn, mlp
    cue        cue only                          rnn, gru_linear, pure_rnn
N_SEEDS seeds. Per (condition, arch, seed, fold) the SUM of resampled hidden
states over the analysed reaches of each mouse in the held-out fold is stored,
with the count, so averages are exact after merging folds.

Resumable: cv_tangling_state.pkl.
Output: cv_tangling_avgs.pkl  {(cond, arch, seed, mouse): (T, H) average}
Run:    cd scripts/mouse_data && conda run -n myosuite python cv_tangling.py [--conds ...]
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

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cv_oof import folds_by_mouse, hidden, train_one, CLS, K_FOLD, VAL_FRAC  # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_cue_train import cue_inputs, delayed_only_inputs, PREP       # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402

N_SEEDS = 3
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"][:N_SEEDS]
ARCHS = {"kin": ["rnn", "gru_linear", "pure_rnn", "mlp"],
         "fb25only": ["rnn", "gru_linear", "pure_rnn", "mlp"],
         "fb50only": ["rnn", "gru_linear", "pure_rnn", "mlp"],
         "cue": ["rnn", "gru_linear", "pure_rnn"]}
STATE = HERE / "cv_tangling_state.pkl"
OUT = HERE / "cv_tangling_avgs.pkl"


def inputs(cond, X):
    if cond == "kin":
        return X, 0
    if cond.endswith("only"):
        return delayed_only_inputs(X, int(cond[2:-4])), PREP
    return cue_inputs(X), PREP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(ARCHS))
    conds = ap.parse_args().conds.split(",")

    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    mouse_of = {g: m for m, d in bm.items() for g in d}
    gids_all = sorted(mouse_of)
    X = np.stack([scaler.transform(bm[mouse_of[g]][g][0]).astype(np.float32) for g in gids_all])
    Y = np.stack([bm[mouse_of[g]][g][1] for g in gids_all]).astype(np.float32)
    fold = folds_by_mouse(mouse_of, K_FOLD)
    fidx = np.array([fold[g] for g in gids_all])

    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    analysed = {g for m in mice for g in bm[m] if g in keep and g in al.get(m, {})
                and g in wk.get(m, {})}
    del al, wk, bm
    print(f"{len(gids_all)} reaches, analysed {len(analysed)}, {len(SEEDS)} seeds, {DEVICE}",
          flush=True)

    state = pickle.load(open(STATE, "rb")) if STATE.exists() else {}
    rng = np.random.default_rng(1)
    for cond in conds:
        U, off = inputs(cond, X)
        Ut, Yt = torch.from_numpy(U), torch.from_numpy(Y)
        for tag in ARCHS[cond]:
            for s in SEEDS:
                for f in range(K_FOLD):
                    key = (cond, tag, s, f)
                    tr = np.where(fidx != f)[0]
                    va = rng.choice(tr, int(len(tr) * VAL_FRAC), replace=False)
                    if key in state:
                        continue
                    t0 = time.time()
                    tr = np.setdiff1d(tr, va)
                    te = np.where(fidx == f)[0]
                    model = train_one(CLS[tag], Ut[tr], Yt[tr], Ut[va], Yt[va], s, off)
                    with torch.no_grad():
                        H = hidden(model, Ut[te].to(DEVICE)).cpu().numpy()[:, off:]
                    sums = {}
                    for j, i in enumerate(te):
                        g = gids_all[i]
                        if g in analysed:
                            m = mouse_of[g]
                            h = resample(H[j])
                            s0, c0 = sums.get(m, (0.0, 0))
                            sums[m] = (s0 + h, c0 + 1)
                    state[key] = sums
                    pickle.dump(state, open(STATE, "wb"))
                    print(f"  {cond:8s} {tag:10s} seed {s:<4} fold {f}  {time.time() - t0:.0f}s",
                          flush=True)

    avgs = {}
    for cond in ARCHS:
        for tag in ARCHS[cond]:
            for s in SEEDS:
                ks = [(cond, tag, s, f) for f in range(K_FOLD)]
                if not all(k in state for k in ks):
                    continue
                for m in mice:
                    tot = sum(state[k][m][0] for k in ks if m in state[k])
                    n = sum(state[k][m][1] for k in ks if m in state[k])
                    avgs[(cond, tag, s, m)] = tot / n
    pickle.dump(avgs, open(OUT, "wb"))
    print(f"wrote {OUT.name}: {len(avgs)} averaged trajectories")


if __name__ == "__main__":
    main()
