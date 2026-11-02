"""
arch_train_v2.py
================
Retrain all four architectures with two defects of arch_train.py fixed.

  1  FULL SEQUENCES.  The original cut each reach into 20-step sliding windows
     for the recurrent models, then extracted hidden states from the full
     89-step reach. The GRU had never seen a sequence that long, so the hidden
     state late in a reach was in a regime it was not optimised for -- and that
     hidden state is exactly what the rotation analysis measures. Every reach is
     89 timesteps, so full sequences batch directly with no padding.

  2  A REAL TEST SET.  The original held out 15% and used it to pick the
     checkpoint, so the reported number was the minimum over 150 epochs on the
     data used to select the model. Now 70/15/15: train, val for checkpointing
     and the LR schedule, and a test set touched exactly once at the end.

Also trains all four architectures under one script so the comparison is not
split across two training regimes.

Gradient-step budget. Windowed training gave ~70 windows per reach and so ~300
batches an epoch; full sequences give ~18. Batch size and epochs are set to keep
the number of updates in the same ballpark rather than dropping it 60-fold.

Outputs:
    arch_{rnn,gru_linear,pure_rnn,mlp}_v2.pt
    arch_scaler_v2.pkl
    arch_train_v2.json    the split, and train/val/test MSE per architecture

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_train_v2.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from arch_common import (
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)

HERE = Path(__file__).parent

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15      # test gets the remainder
LR = 1e-3
EPOCHS_SEQ = 600                       # recurrent: few batches per epoch
EPOCHS_FLAT = 150                      # MLP: many
BATCH_SEQ = 16
BATCH_FLAT = 256
PATIENCE = 40

ARCHS = [("rnn", MuscleRNN, True), ("gru_linear", MuscleGRULinear, True),
         ("pure_rnn", MusclePureRNN, True), ("mlp", MuscleMLP, False)]
OUT = HERE / "arch_train_v2.json"


def run_epoch(model, loader, optim, crit, train):
    model.train(train)
    tot = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if train:
                optim.zero_grad()
            pred = model(xb)
            loss = crit(pred, yb)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            tot += loss.item() * len(xb)
            n += len(xb)
    return tot / max(n, 1)


def evaluate(model, loader, crit):
    return run_epoch(model, loader, None, crit, False)


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")

    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    reaches = [(m, gid, v) for m, d in by_mouse.items() for gid, v in d.items()]
    lens = {v[0].shape[0] for _, _, v in reaches}
    print(f"{len(reaches)} reaches from {len(by_mouse)} mice; "
          f"timesteps per reach: {sorted(lens)}")
    if len(lens) > 1:
        raise SystemExit("reaches differ in length - full-sequence batching "
                         "would need padding; not handled")

    # ---- 70 / 15 / 15 over WHOLE reaches -----------------------------------
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(reaches))
    n_tr = int(len(reaches) * TRAIN_FRAC)
    n_va = int(len(reaches) * VAL_FRAC)
    idx = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va],
           "test": perm[n_tr + n_va:]}
    split = {k: [reaches[i] for i in v] for k, v in idx.items()}
    print("split over whole reaches: "
          + ", ".join(f"{k} {len(v)}" for k, v in split.items()))
    for k, v in split.items():
        mice = sorted({m for m, _, _ in v}, key=int)
        print(f"   {k:5s} mice present: {mice}")

    scaler = StandardScaler().fit(
        np.concatenate([v[0] for _, _, v in split["train"]], axis=0))
    in_sz = split["train"][0][2][0].shape[1]
    out_sz = split["train"][0][2][1].shape[1]
    print(f"inputs {in_sz}  targets {out_sz}\n")

    def arrays(part):
        X = np.stack([scaler.transform(v[0]).astype(np.float32)
                      for _, _, v in split[part]])
        y = np.stack([v[1] for _, _, v in split[part]])
        return X, y

    data = {p: arrays(p) for p in split}

    def seq_loader(part, shuffle):
        X, y = data[part]
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                          batch_size=BATCH_SEQ, shuffle=shuffle)

    def flat_loader(part, shuffle):
        X, y = data[part]
        X = X.reshape(-1, X.shape[-1])
        y = y.reshape(-1, y.shape[-1])
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                          batch_size=BATCH_FLAT, shuffle=shuffle)

    results = {}
    for tag, cls, is_seq in ARCHS:
        make = seq_loader if is_seq else flat_loader
        epochs = EPOCHS_SEQ if is_seq else EPOCHS_FLAT
        tr, va, te = make("train", True), make("val", False), make("test", False)
        steps = len(tr) * epochs
        print(f"Training {tag} ({'full sequences' if is_seq else 'per timestep'}, "
              f"{len(tr)} batches x {epochs} epochs = {steps:,} updates)")

        torch.manual_seed(SEED)
        model = cls(in_sz, out_sz).to(DEVICE)
        optim = torch.optim.Adam(model.parameters(), lr=LR)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, patience=PATIENCE, factor=0.5)
        crit = nn.MSELoss()
        ckpt = HERE / f"arch_{tag}_v2.pt"
        best, best_ep = float("inf"), 0
        for ep in range(1, epochs + 1):
            trl = run_epoch(model, tr, optim, crit, True)
            val = evaluate(model, va, crit)
            sched.step(val)
            if val < best:
                best, best_ep = val, ep
                torch.save(model.state_dict(), ckpt)
            if ep % max(1, epochs // 6) == 0 or ep == 1:
                print(f"  epoch {ep:4d}  train={trl:.5f}  val={val:.5f}  "
                      f"best={best:.5f} @{best_ep}")

        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=True))
        model.eval()
        tr_mse = evaluate(model, make("train", False), crit)
        te_mse = evaluate(model, te, crit)
        results[tag] = {"train": tr_mse, "val": best, "test": te_mse,
                        "best_epoch": best_ep, "updates": steps,
                        "params": sum(p.numel() for p in model.parameters())}
        print(f"  -> train {tr_mse:.5f}  val {best:.5f}  TEST {te_mse:.5f}\n")

    with open(HERE / "arch_scaler_v2.pkl", "wb") as f:
        pickle.dump(scaler, f)
    json.dump({"seed": SEED,
               "split": {k: [int(g) for _, g, _ in v] for k, v in split.items()},
               "results": results}, open(OUT, "w"), indent=1)

    print("=" * 62)
    print(f"  {'model':12s}{'params':>10}{'train':>10}{'val':>10}{'TEST':>10}")
    for tag, _, _ in ARCHS:
        r = results[tag]
        print(f"  {tag:12s}{r['params']:>10,}{r['train']:>10.5f}"
              f"{r['val']:>10.5f}{r['test']:>10.5f}")
    print(f"\nWrote {OUT.name}, arch_scaler_v2.pkl and four *_v2.pt checkpoints")
    print("Test MSE is the honest number: that split was never used for "
          "checkpointing or the LR schedule.")


if __name__ == "__main__":
    main()
