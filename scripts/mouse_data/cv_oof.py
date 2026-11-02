"""
cv_oof.py
=========
Out-of-fold (cross-validated) hidden states: does any network result depend on
analysing reaches the network was trained on?

67% of the 203 analysed reaches were in the original training split, so their
hidden states partly reflect memorised reaches. Here every reach's hidden state
comes from a network that never trained on it.

    folds       5-fold over all simulated reaches of the neural mice,
                stratified by mouse (seeded); in each fold 15% of the training
                reaches are held out for early stopping
    conditions  kin  -- kinematics-driven (input = scaled kinematics), archs
                        rnn, gru_linear, pure_rnn, mlp
                cue  -- cue-only (arch_cue_train.cue_inputs), recurrent archs
    seeds       first N_SEEDS of arch_seeds.json
    training    as arch_seeds.py / arch_cue_train.py: Adam 1e-3,
                ReduceLROnPlateau(40), grad clip 1, batch 16 sequences, max 600
                epochs, early stop after 100 without validation improvement.
                (The MLP is trained on whole sequences here, not on flattened
                timesteps as in arch_seeds.py -- same model, same loss.)

Per (condition, arch, seed): out-of-fold test R^2 over all reaches, and the
per-reach metrics (reach_all_metrics.reach_metrics) of the analysed reaches, in
best_seed_null.py's cache format.

Resumable: each (condition, arch, seed, fold) result is appended to
cv_oof_state.pkl as it finishes; rerunning skips what is done.

Outputs:
    cv_oof_state.pkl                   per-fold results (resume state)
    cv_oof_points_{kin,cue}.pkl        {(mouse, arch, seed): {metric: (n_reach,)}}
    cv_oof_fit.json                    out-of-fold test R^2

Run:  cd scripts/mouse_data && conda run -n myosuite python cv_oof.py [--conds kin,cue]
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import (MuscleRNN, MuscleGRULinear, MusclePureRNN, MuscleMLP,  # noqa: E402
                         DEVICE, load_reaches_by_mouse, neural_mice)
from arch_cue_train import cue_inputs, PREP                            # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from reach_all_metrics import METRICS, reach_metrics                   # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402

N_SEEDS, K_FOLD, VAL_FRAC = 5, 5, 0.15
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"][:N_SEEDS]
CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN,
       "mlp": MuscleMLP}
ARCHS = {"kin": ["rnn", "gru_linear", "pure_rnn", "mlp"], "cue": ["rnn", "gru_linear", "pure_rnn"]}
LR, BATCH, EPOCHS, PATIENCE_LR, PATIENCE_STOP = 1e-3, 16, 600, 40, 100
STATE = HERE / "cv_oof_state.pkl"


def folds_by_mouse(mouse_of, k, seed=0):
    rng = np.random.default_rng(seed)
    fold = {}
    for m in sorted(set(mouse_of.values()), key=int):
        gs = sorted(g for g, mm in mouse_of.items() if mm == m)
        for i, g in enumerate(rng.permutation(gs)):
            fold[int(g)] = i % k
    return fold


def hidden(model, U):
    if isinstance(model, MuscleMLP):
        return model._hidden(U)
    return model.rnn(U)[0]


def train_one(cls, U_tr, Y_tr, U_va, Y_va, seed, offset):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cls(U_tr.shape[-1], Y_tr.shape[-1]).to(DEVICE)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(U_tr, Y_tr), batch_size=BATCH, shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=PATIENCE_LR, factor=0.5)
    crit = nn.MSELoss()
    Uv, Yv = U_va.to(DEVICE), Y_va.to(DEVICE)
    best, since, best_state = float("inf"), 0, None
    for _ in range(EPOCHS):
        model.train()
        for ub, yb in dl:
            ub, yb = ub.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(ub)[:, offset:], yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = crit(model(Uv)[:, offset:], Yv).item()
        sched.step(v)
        if v < best:
            best, since = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE_STOP:
                break
    model.load_state_dict(best_state)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="kin,cue")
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
    ana = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {})
                     and g in wk.get(m, {})) for m in mice}
    del al, wk
    for m in mice:
        assert len(ana[m]) == len(ref[m]["m1"]["circ"]), f"gid mismatch M{m}"
    pos = {g: i for i, g in enumerate(gids_all)}
    print(f"{len(gids_all)} reaches, {K_FOLD} folds (sizes "
          f"{np.bincount(fidx).tolist()}), analysed {sum(map(len, ana.values()))}; {DEVICE}")

    state = pickle.load(open(STATE, "rb")) if STATE.exists() else {}
    rng = np.random.default_rng(1)
    for cond in conds:
        U = X if cond == "kin" else cue_inputs(X)
        offset = 0 if cond == "kin" else PREP
        Ut, Yt = torch.from_numpy(U), torch.from_numpy(Y)
        for tag in ARCHS[cond]:
            for s in SEEDS:
                for f in range(K_FOLD):
                    key = (cond, tag, s, f)
                    if key in state:
                        continue
                    t0 = time.time()
                    tr = np.where(fidx != f)[0]
                    te = np.where(fidx == f)[0]
                    va = rng.choice(tr, int(len(tr) * VAL_FRAC), replace=False)
                    tr = np.setdiff1d(tr, va)
                    model = train_one(CLS[tag], Ut[tr], Yt[tr], Ut[va], Yt[va], s, offset)
                    with torch.no_grad():
                        Ute = Ut[te].to(DEVICE)
                        pred = model(Ute)[:, offset:].cpu().numpy()
                        H = hidden(model, Ute).cpu().numpy()[:, offset:]
                    sse = float(np.sum((pred - Y[te]) ** 2))
                    mets = {}
                    for j, i in enumerate(te):
                        g = gids_all[i]
                        if any(g in ana[m] for m in mice):
                            v = reach_metrics(resample(H[j]))
                            mets[g] = {mk: v[mk] for mk, _ in METRICS}
                    state[key] = {"sse": sse, "n": int(len(te)), "metrics": mets}
                    pickle.dump(state, open(STATE, "wb"))
                    print(f"  {cond} {tag:10s} seed {s:<5} fold {f}  "
                          f"{time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------- assemble
    mu = Y.reshape(-1, Y.shape[-1]).mean(0)
    sst = float(np.sum((Y - mu) ** 2))
    fit = {}
    for cond in conds:
        pts = {}
        for tag in ARCHS[cond]:
            for s in SEEDS:
                ks = [(cond, tag, s, f) for f in range(K_FOLD)]
                if not all(k in state for k in ks):
                    continue
                fit[f"{cond}|{tag}|{s}"] = 1 - sum(state[k]["sse"] for k in ks) / sst
                merged = {g: v for k in ks for g, v in state[k]["metrics"].items()}
                for m in mice:
                    pts[(m, tag, s)] = {mk: np.array([merged[g][mk] for g in ana[m]], float)
                                        for mk, _ in METRICS}
        pickle.dump(pts, open(HERE / f"cv_oof_points_{cond}.pkl", "wb"))
    json.dump(fit, open(HERE / "cv_oof_fit.json", "w"), indent=1)
    for cond in conds:
        for tag in ARCHS[cond]:
            r = [fit[f"{cond}|{tag}|{s}"] for s in SEEDS if f"{cond}|{tag}|{s}" in fit]
            if r:
                print(f"{cond} {tag:10s} out-of-fold test R2 median {np.median(r):.3f} "
                      f"[{min(r):.3f}-{max(r):.3f}]")
    print("wrote cv_oof_points_*.pkl, cv_oof_fit.json")


if __name__ == "__main__":
    main()
