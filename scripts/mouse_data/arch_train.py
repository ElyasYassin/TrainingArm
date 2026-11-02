"""
arch_train.py
=============
Train one RNN (GRU) and one MLP to map mouse reach kinematics -> simulated
muscle activations, pooling all reaches from the 8 sim mice (SimulationResults/).

Both models share:
  - the same 18-dim kinematic input and 21-dim muscle target
  - the same StandardScaler (fit on training reaches only)
  - hidden width HIDDEN_SIZE (arch_common)

RNN trains on SEQ_LEN sliding windows; MLP trains per-timestep. A held-out set
of reaches is used only to checkpoint the best model.

Outputs (scripts/mouse_data/):
  arch_rnn.pt      arch_mlp.pt      arch_scaler.pkl

Run in the myosuite env:
    cd scripts/mouse_data && python arch_train.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

from arch_common import (
    MuscleMLP, MuscleRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)

HERE = Path(__file__).parent

SEQ_LEN     = 20
VAL_FRAC    = 0.15      # fraction of reaches held out for checkpointing
LR          = 1e-3
EPOCHS      = 150
BATCH_SIZE  = 64
SEED        = 42


# ---------------------------------------------------------------------------
# Windowing for the RNN
# ---------------------------------------------------------------------------

def make_windows(X, y, seq_len=SEQ_LEN):
    n = len(X) - seq_len + 1
    if n <= 0:
        return None
    Xs = np.stack([X[i:i + seq_len] for i in range(n)])
    ys = np.stack([y[i:i + seq_len] for i in range(n)])
    return Xs, ys


class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# ---------------------------------------------------------------------------
# Training loop (shared)
# ---------------------------------------------------------------------------

def run_epoch(model, loader, optim, crit, train):
    model.train(train)
    tot, n = 0.0, 0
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


def train_model(model, train_loader, val_loader, ckpt_path, tag):
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=15, factor=0.5)
    crit  = nn.MSELoss()
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_loader, optim, crit, True)
        va = run_epoch(model, val_loader,   optim, crit, False)
        sched.step(va)
        if va < best:
            best = va
            torch.save(model.state_dict(), ckpt_path)
        if epoch % 10 == 0 or epoch == 1:
            lr = optim.param_groups[0]["lr"]
            print(f"  [{tag}] epoch {epoch:3d}  train={tr:.5f}  val={va:.5f}  "
                  f"lr={lr:.1e}  best={best:.5f}")
    print(f"  [{tag}] best val MSE = {best:.5f}  -> {ckpt_path.name}")
    return best


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")

    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    reaches = [(m, gid, v) for m, d in by_mouse.items() for gid, v in d.items()]
    print(f"Loaded {len(reaches)} usable reaches from {len(by_mouse)} mice "
          f"({sorted(by_mouse, key=int)})")

    # ---- train/val split over WHOLE reaches (no window leakage) -------------
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(reaches))
    n_val = max(1, int(len(reaches) * VAL_FRAC))
    val_ids = set(perm[:n_val].tolist())
    train_reaches = [reaches[i] for i in range(len(reaches)) if i not in val_ids]
    val_reaches   = [reaches[i] for i in range(len(reaches)) if i in val_ids]
    print(f"Train reaches: {len(train_reaches)}  |  Val reaches: {len(val_reaches)}")

    # ---- fit scaler on training inputs only ---------------------------------
    X_train_all = np.concatenate([v[0] for _, _, v in train_reaches], axis=0)
    scaler = StandardScaler().fit(X_train_all)
    input_size  = X_train_all.shape[1]
    output_size = train_reaches[0][2][1].shape[1]
    print(f"Input features: {input_size}  |  Muscle targets: {output_size}\n")

    def scaled(reach_list):
        return [(scaler.transform(v[0]).astype(np.float32), v[1]) for _, _, v in reach_list]

    train_s = scaled(train_reaches)
    val_s   = scaled(val_reaches)

    # ============ RNN (windowed) =============================================
    print("Training RNN (GRU)...")

    def windowed_loader(pairs, shuffle):
        Xs, ys = [], []
        for X, y in pairs:
            w = make_windows(X, y)
            if w:
                Xs.append(w[0]); ys.append(w[1])
        X_all, y_all = np.concatenate(Xs), np.concatenate(ys)
        return DataLoader(WindowDataset(X_all, y_all), batch_size=BATCH_SIZE, shuffle=shuffle)

    rnn = MuscleRNN(input_size, output_size).to(DEVICE)
    train_model(rnn, windowed_loader(train_s, True), windowed_loader(val_s, False),
                HERE / "arch_rnn.pt", "RNN")

    # ============ MLP (per-timestep) =========================================
    print("\nTraining MLP (per-timestep)...")

    def flat_loader(pairs, shuffle):
        X_all = np.concatenate([X for X, _ in pairs], axis=0)
        y_all = np.concatenate([y for _, y in pairs], axis=0)
        ds = TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y_all))
        return DataLoader(ds, batch_size=256, shuffle=shuffle)

    mlp = MuscleMLP(input_size, output_size).to(DEVICE)
    train_model(mlp, flat_loader(train_s, True), flat_loader(val_s, False),
                HERE / "arch_mlp.pt", "MLP")

    # ---- save scaler --------------------------------------------------------
    with open(HERE / "arch_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"\nSaved arch_rnn.pt, arch_mlp.pt, arch_scaler.pkl to {HERE}")


if __name__ == "__main__":
    main()
