"""
Mouse reaching RNN pipeline.

Trains a GRU to predict muscle activations at each timestep from:
  - current proprioceptive state (joint angles, joint speeds, hand/elbow position)
  - future positional information (hand position FUTURE_HORIZON steps ahead)

Input files (DATA_DIR):
  muscle_solution_adjusted_kinematics_N.sto   -- joints + activations
  muscle_kinematics_adjusted_kinematics_N.csv -- Vec3 hand/elbow markers

Output:
  muscle_predictor_best.pt  -- best-val checkpoint
  muscle_scaler.pkl         -- fitted StandardScaler for inference
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "mouse_data"
N_TRIALS = 10
TRAIN_TRIALS = list(range(1, 9))   # trials 1–8
VAL_TRIALS   = [9, 10]

SEQ_LEN        = 20   # timesteps per training window
FUTURE_HORIZON = 0    # steps ahead for optional future joint features (0 = disabled)

# Optional extra future features fed to the model
USE_FUTURE_JOINTS = False   # joint angles/speeds at FUTURE_HORIZON steps ahead

# Model
RNN_TYPE    = "GRU"   # "GRU" or "LSTM"
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.2

# Training
LR         = 1e-3
EPOCHS     = 150
BATCH_SIZE = 64
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# File parsers
# ---------------------------------------------------------------------------

def _skip_header(path: Path) -> int:
    """Return the 0-based line index of the row after 'endheader'."""
    with open(path) as f:
        for i, line in enumerate(f):
            if line.strip() == "endheader":
                return i + 1
    raise ValueError(f"'endheader' not found in {path}")


def parse_sto(path: Path) -> dict[str, np.ndarray]:
    """
    Parse an OpenSim .sto file.

    Returns a dict mapping column name -> 1-D float64 array.
    Skips the metadata header block (everything before 'endheader').
    """
    skip = _skip_header(path)
    with open(path) as f:
        lines = f.readlines()

    col_names = lines[skip].strip().split("\t")
    data_lines = [l.strip().split("\t") for l in lines[skip + 1:] if l.strip()]
    data = np.array(data_lines, dtype=np.float64)

    return {col: data[:, i] for i, col in enumerate(col_names)}


def parse_csv(path: Path) -> dict[str, np.ndarray]:
    """
    Parse an OpenSim Vec3 marker .csv file.

    Each non-time column holds 'x,y,z' as a single string.
    Returns a flat dict: time, <marker>_x, <marker>_y, <marker>_z.
    """
    skip = _skip_header(path)
    with open(path) as f:
        lines = f.readlines()

    col_names = lines[skip].strip().split("\t")
    data_lines = [l.strip().split("\t") for l in lines[skip + 1:] if l.strip()]

    out: dict[str, np.ndarray] = {}
    for ci, col in enumerate(col_names):
        if col == "time":
            out["time"] = np.array([row[ci] for row in data_lines], dtype=np.float64)
        else:
            marker = col.split("/")[-1]   # e.g. "/markerset/handm" -> "handm"
            xyz = np.array(
                [row[ci].split(",") for row in data_lines], dtype=np.float64
            )
            out[f"{marker}_x"] = xyz[:, 0]
            out[f"{marker}_y"] = xyz[:, 1]
            out[f"{marker}_z"] = xyz[:, 2]
    return out


# ---------------------------------------------------------------------------
# Column classification
# ---------------------------------------------------------------------------

def classify_columns(sto: dict) -> tuple[list, list, list]:
    """Return (angle_cols, speed_cols, activation_cols) from a parsed STO dict."""
    angle_cols      = [c for c in sto if c.endswith("/value")]
    speed_cols      = [c for c in sto if c.endswith("/speed")]
    activation_cols = [c for c in sto if c.endswith("/activation")]
    return angle_cols, speed_cols, activation_cols


# ---------------------------------------------------------------------------
# Per-trial feature/label construction
# ---------------------------------------------------------------------------

def build_trial_arrays(trial_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) float32 arrays for a single trial.

    X shape: (T_valid, n_features)
    y shape: (T_valid, n_activations)

    T_valid = T - FUTURE_HORIZON, because the last FUTURE_HORIZON steps
    have no future target available.
    """
    sto_path = DATA_DIR / f"muscle_solution_adjusted_kinematics_{trial_idx}.sto"
    csv_path = DATA_DIR / f"muscle_kinematics_adjusted_kinematics_{trial_idx}.csv"

    sto = parse_sto(sto_path)
    csv = parse_csv(csv_path)

    angle_cols, speed_cols, activation_cols = classify_columns(sto)

    T = min(
        len(next(iter(sto.values()))),
        len(csv["time"]),
    )
    H = FUTURE_HORIZON

    def arr(d, cols, rows):
        return np.stack([d[c][rows] for c in cols], axis=1)

    T_valid = T - H if H > 0 else T
    cur = slice(0, T_valid)

    angles      = arr(sto, angle_cols,      cur)
    speeds      = arr(sto, speed_cols,      cur)
    activations = arr(sto, activation_cols, cur)

    hand_cur  = np.stack([csv["handm_x"][cur], csv["handm_y"][cur], csv["handm_z"][cur]], axis=1)
    elbow_cur = np.stack([csv["elbow_x"][cur], csv["elbow_y"][cur], csv["elbow_z"][cur]], axis=1)

    parts = [angles, speeds, hand_cur, elbow_cur]

    if USE_FUTURE_JOINTS and H > 0:
        fut = slice(H, T_valid + H)
        parts.append(arr(sto, angle_cols, fut))
        parts.append(arr(sto, speed_cols, fut))

    X = np.concatenate(parts, axis=1).astype(np.float32)
    y = activations.astype(np.float32)

    return X, y


# ---------------------------------------------------------------------------
# Sliding-window dataset
# ---------------------------------------------------------------------------

def make_windows(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window of SEQ_LEN steps over (X, y) from one trial."""
    n = len(X) - SEQ_LEN + 1
    if n <= 0:
        raise ValueError(f"Trial too short ({len(X)}) for SEQ_LEN={SEQ_LEN}")
    Xs = np.stack([X[i : i + SEQ_LEN] for i in range(n)])
    ys = np.stack([y[i : i + SEQ_LEN] for i in range(n)])
    return Xs, ys


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MuscleRNN(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        rnn_cls = nn.GRU if RNN_TYPE == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            input_size,
            HIDDEN_SIZE,
            NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE // 2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_SIZE // 2, output_size),
            nn.Sigmoid(),   # muscle activations in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)   # (B, T, hidden)
        return self.head(out)  # (B, T, n_activations)


# ---------------------------------------------------------------------------
# Training / evaluation passes
# ---------------------------------------------------------------------------

def run_epoch(model, loader, optimizer, criterion, train: bool):
    model.train(train)
    total_loss, total_n = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            if train:
                optimizer.zero_grad()
            pred = model(X_b)
            loss = criterion(pred, y_b)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(X_b)
            total_n    += len(X_b)
    return total_loss / total_n


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Device: {DEVICE}")
    print(f"Train trials: {TRAIN_TRIALS}  |  Val trials: {VAL_TRIALS}")
    print(f"SEQ_LEN={SEQ_LEN}, FUTURE_HORIZON={FUTURE_HORIZON}\n")

    # ---- load raw per-trial arrays ----------------------------------------
    train_raw, val_raw = [], []
    for split, indices in [("train", TRAIN_TRIALS), ("val", VAL_TRIALS)]:
        for i in indices:
            X, y = build_trial_arrays(i)
            print(f"  Trial {i:2d} [{split}]: {len(X)} timesteps  "
                  f"X={X.shape[1]} features  y={y.shape[1]} activations")
            (train_raw if split == "train" else val_raw).append((X, y))

    # ---- fit scaler on training data only ----------------------------------
    X_train_all = np.concatenate([x for x, _ in train_raw], axis=0)
    scaler = StandardScaler()
    scaler.fit(X_train_all)

    def scale_and_window(pairs):
        all_X, all_y = [], []
        for X, y in pairs:
            Xs, ys = make_windows(scaler.transform(X).astype(np.float32), y)
            all_X.append(Xs)
            all_y.append(ys)
        return np.concatenate(all_X), np.concatenate(all_y)

    X_tr, y_tr = scale_and_window(train_raw)
    X_va, y_va = scale_and_window(val_raw)
    print(f"\nWindows — train: {len(X_tr)}  val: {len(X_va)}")

    train_loader = DataLoader(WindowDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(WindowDataset(X_va, y_va), batch_size=BATCH_SIZE)

    # ---- model, optimizer, scheduler ---------------------------------------
    input_size  = X_tr.shape[-1]
    output_size = y_tr.shape[-1]
    print(f"Input features: {input_size}  |  Output (activations): {output_size}\n")

    model     = MuscleRNN(input_size, output_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=15, factor=0.5, verbose=False
    )
    criterion = nn.MSELoss()

    # ---- training loop -----------------------------------------------------
    best_val  = float("inf")
    ckpt_path = Path(__file__).parent / "muscle_predictor_best.pt"

    for epoch in range(1, EPOCHS + 1):
        tr_loss = run_epoch(model, train_loader, optimizer, criterion, train=True)
        va_loss = run_epoch(model, val_loader,   optimizer, criterion, train=False)
        scheduler.step(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), ckpt_path)

        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:3d}  train={tr_loss:.5f}  val={va_loss:.5f}  "
                  f"lr={lr_now:.2e}  best_val={best_val:.5f}")

    # ---- save scaler -------------------------------------------------------
    scaler_path = Path(__file__).parent / "muscle_scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nBest val MSE : {best_val:.5f}")
    print(f"Model saved : {ckpt_path}")
    print(f"Scaler saved: {scaler_path}")


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    main()
