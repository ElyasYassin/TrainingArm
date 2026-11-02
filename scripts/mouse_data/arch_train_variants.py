"""
arch_train_variants.py
======================
Train two more architectures under conditions identical to arch_train.py, so
their hidden states can be dropped into the rotation pipeline beside the
existing RNN and MLP.

    gru_linear   GRU (2x128) + a single linear readout
    pure_rnn     vanilla tanh RNN (2x128) + a single linear readout

Why both. The existing comparison is MuscleRNN (GRU + a 2-layer MLP head)
against MuscleMLP (a per-timestep MLP). Because the "RNN" contains an MLP, any
difference between them could come from the head rather than from recurrence.
These two separate the factors:

    model        cell            readout head
    rnn          GRU             MLP  (128 -> 64 -> 21)
    gru_linear   GRU             linear (128 -> 21)
    pure_rnn     vanilla RNN     linear (128 -> 21)
    mlp          none            --

gru_linear vs rnn isolates the head; pure_rnn vs gru_linear isolates gating.

Everything else is held fixed: the same SEED, the same whole-reach train/val
split, the same scaler (loaded from arch_scaler.pkl if present so it is
literally the fit arch_train.py used), the same optimiser, schedule and epochs.

Outputs:
    arch_gru_linear.pt, arch_pure_rnn.pt

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_train_variants.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from arch_common import (
    MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_train import (
    SEED, VAL_FRAC, BATCH_SIZE, make_windows, WindowDataset, train_model,
)

HERE = Path(__file__).parent
VARIANTS = [("gru_linear", MuscleGRULinear), ("pure_rnn", MusclePureRNN)]


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")

    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    reaches = [(m, gid, v) for m, d in by_mouse.items() for gid, v in d.items()]
    print(f"Loaded {len(reaches)} usable reaches from {len(by_mouse)} mice")

    # identical split to arch_train.py -- same seed, same ordering
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(reaches))
    n_val = max(1, int(len(reaches) * VAL_FRAC))
    val_ids = set(perm[:n_val].tolist())
    train_reaches = [reaches[i] for i in range(len(reaches)) if i not in val_ids]
    val_reaches = [reaches[i] for i in range(len(reaches)) if i in val_ids]
    print(f"Train reaches: {len(train_reaches)}  |  Val reaches: {len(val_reaches)}")

    # reuse the existing scaler so the inputs are bit-identical to the originals
    sp = HERE / "arch_scaler.pkl"
    if sp.exists():
        scaler = pickle.load(open(sp, "rb"))
        print("Reusing arch_scaler.pkl")
    else:
        scaler = StandardScaler().fit(
            np.concatenate([v[0] for _, _, v in train_reaches], axis=0))
        print("arch_scaler.pkl missing - refit on training inputs")

    def scaled(rs):
        return [(scaler.transform(v[0]).astype(np.float32), v[1]) for _, _, v in rs]

    train_s, val_s = scaled(train_reaches), scaled(val_reaches)
    input_size = train_s[0][0].shape[1]
    output_size = train_s[0][1].shape[1]
    print(f"Input features: {input_size}  |  Muscle targets: {output_size}\n")

    def windowed_loader(pairs, shuffle):
        Xs, ys = [], []
        for X, y in pairs:
            w = make_windows(X, y)
            if w:
                Xs.append(w[0]); ys.append(w[1])
        return DataLoader(WindowDataset(np.concatenate(Xs), np.concatenate(ys)),
                          batch_size=BATCH_SIZE, shuffle=shuffle)

    tr_loader = windowed_loader(train_s, True)
    va_loader = windowed_loader(val_s, False)

    results = {}
    for tag, cls in VARIANTS:
        print(f"Training {tag}...")
        torch.manual_seed(SEED)          # same init draw for each variant
        model = cls(input_size, output_size).to(DEVICE)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"  {n_par:,} parameters")
        best = train_model(model, tr_loader, va_loader,
                           HERE / f"arch_{tag}.pt", tag)
        results[tag] = best
        print()

    print("best validation MSE")
    for tag, v in results.items():
        print(f"  {tag:12s} {v:.5f}")
    print("\n(compare against the RNN and MLP values printed by arch_train.py)")


if __name__ == "__main__":
    main()
