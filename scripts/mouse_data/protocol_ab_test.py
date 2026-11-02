"""
protocol_ab_test.py
===================
Does full-sequence training actually beat 20-step windowed training?

The earlier comparison was not controlled. v1 val MSE and v2 val MSE came from
different splits, v1 trained on 85% of reaches against v2's 70%, and because
both used the same seed and permutation, v1 trained on the very reaches that
became v2's test set. Nothing could be concluded from it.

This holds everything fixed except the training protocol:

    same train / val / test split (the one in arch_train_v2.json)
    same scaler, same architectures, same optimiser and LR schedule
    best-val checkpointing for both, so each protocol is at its own best
    both evaluated on FULL 89-step sequences -- which is how the models are
    actually used when hidden states are extracted, and is the whole point

Windowed models see 20-step windows in training and 89-step reaches at test, so
this measures the mismatch rather than hiding it.

Outputs:
    protocol_ab_test.json

Run:  cd scripts/mouse_data && conda run -n myosuite python protocol_ab_test.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from arch_common import (
    MuscleRNN, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)

HERE = Path(__file__).parent
SEED = 42
SEQ_LEN = 20
LR = 1e-3
BATCH_SEQ, BATCH_WIN = 16, 64
EPOCHS_SEQ, EPOCHS_WIN = 600, 60      # both generous; best-val checkpoint decides
PATIENCE = 40
ARCHS = [("rnn", MuscleRNN), ("gru_linear", MuscleGRULinear),
         ("pure_rnn", MusclePureRNN)]
OUT = HERE / "protocol_ab_test.json"


def run_epoch(model, loader, optim, crit, train):
    model.train(train)
    tot = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if train:
                optim.zero_grad()
            loss = crit(model(xb), yb)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            tot += loss.item() * len(xb)
            n += len(xb)
    return tot / max(n, 1)


def main():
    torch.manual_seed(SEED)
    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    lookup = {gid: v for d in by_mouse.values() for gid, v in d.items()}

    part = {}
    for name, gids in meta["split"].items():
        X = np.stack([scaler.transform(lookup[g][0]).astype(np.float32)
                      for g in gids if g in lookup])
        y = np.stack([lookup[g][1] for g in gids if g in lookup])
        part[name] = (X, y)
        print(f"{name:6s} {X.shape[0]:4d} reaches  {X.shape}")
    in_sz, out_sz = part["train"][0].shape[-1], part["train"][1].shape[-1]

    def seq_loader(name, shuffle, bs):
        X, y = part[name]
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                          batch_size=bs, shuffle=shuffle)

    def win_loader(name, shuffle):
        X, y = part[name]
        Xs, ys = [], []
        for i in range(len(X)):
            n = X.shape[1] - SEQ_LEN + 1
            Xs.append(np.stack([X[i, j:j + SEQ_LEN] for j in range(n)]))
            ys.append(np.stack([y[i, j:j + SEQ_LEN] for j in range(n)]))
        Xa, ya = np.concatenate(Xs), np.concatenate(ys)
        return DataLoader(TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya)),
                          batch_size=BATCH_WIN, shuffle=shuffle)

    crit = nn.MSELoss()
    # test is always full sequences -- that is how the models get used
    test_full = seq_loader("test", False, BATCH_SEQ)
    val_full = seq_loader("val", False, BATCH_SEQ)

    results = {}
    for tag, cls in ARCHS:
        for proto in ("full", "windowed"):
            if proto == "full":
                tr, va = seq_loader("train", True, BATCH_SEQ), val_full
                epochs = EPOCHS_SEQ
            else:
                tr = win_loader("train", True)
                va = win_loader("val", False)      # val in-protocol, for checkpointing
                epochs = EPOCHS_WIN
            torch.manual_seed(SEED)
            model = cls(in_sz, out_sz).to(DEVICE)
            optim = torch.optim.Adam(model.parameters(), lr=LR)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim, patience=PATIENCE, factor=0.5)
            ckpt = HERE / f"_ab_{tag}_{proto}.pt"
            best = float("inf")
            for ep in range(1, epochs + 1):
                run_epoch(model, tr, optim, crit, True)
                v = run_epoch(model, va, None, crit, False)
                sched.step(v)
                if v < best:
                    best = v
                    torch.save(model.state_dict(), ckpt)
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                             weights_only=True))
            model.eval()
            # the number that matters: full-sequence test error
            te = run_epoch(model, test_full, None, crit, False)
            vf = run_epoch(model, val_full, None, crit, False)
            results[f"{tag}|{proto}"] = {
                "test_full": te, "val_full": vf, "updates": len(tr) * epochs}
            print(f"  {tag:11s}{proto:9s} val(full) {vf:.5f}  TEST(full) {te:.5f}  "
                  f"({len(tr) * epochs:,} updates)")
            ckpt.unlink(missing_ok=True)

    print(f"\n{'='*70}")
    print("full-sequence test MSE, both protocols on the same split")
    print(f"{'='*70}")
    print(f"  {'architecture':14s}{'windowed':>12}{'full-seq':>12}{'change':>12}")
    wins = 0
    for tag, _ in ARCHS:
        w = results[f"{tag}|windowed"]["test_full"]
        f = results[f"{tag}|full"]["test_full"]
        better = f < w
        wins += better
        print(f"  {tag:14s}{w:12.5f}{f:12.5f}{100*(f-w)/w:+11.1f}%"
              + ("  full-seq better" if better else "  windowed better"))
    print(f"\nfull-sequence training wins in {wins}/{len(ARCHS)} architectures")
    json.dump(results, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
