"""
arch_common.py
==============
Shared data loading + model definitions for the architecture comparison:
train an RNN (GRU) and an MLP to map mouse reach KINEMATICS -> simulated MUSCLE
activations, using the per-mouse reaches in SimulationResults/.

Both models are trained globally (all 8 sim mice pooled). For the rotational
analysis, hidden-layer activity is later extracted per-mouse so each mouse's
reaches act as jPCA conditions -- mirroring rotation_metrics_corr.py.

Input  X (18 dims): 6 joint angles (/value) + 6 joint speeds (/speed)
                    + handm (x,y,z) + elbow (x,y,z)   from muscle_solution_*.sto
                    and muscle_kinematics_*.csv
Target y (21 dims): 21 muscle /activation channels

Reused by arch_train.py and arch_rotation_corr.py.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Reuse the battle-tested OpenSim parsers from the flat-trial RNN pipeline.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # scripts/
from mouse_rnn_training import parse_sto, parse_csv, classify_columns  # noqa: E402

# ---------------------------------------------------------------------------
# Config shared across train + analysis
# ---------------------------------------------------------------------------

SIM_DIR     = Path(__file__).parent / "SimulationResults"
REACHES_JSON = Path(__file__).parent / "df_reaches.json"
MAT_DIR     = Path(__file__).parent / "jpca_mouse_ephys"

HIDDEN_SIZE = 128          # hidden width, shared by RNN and MLP for a fair comparison
NUM_LAYERS  = 2
DROPOUT     = 0.2

# A reach whose muscle solution is essentially all-zero is a non-converged /
# degenerate OpenSim result -- drop it (same logic as rnn_kinematics_jpca).
ACT_MIN = 0.01

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# reach global-id -> mouse id
# ---------------------------------------------------------------------------

def load_idx_to_mouse() -> dict[int, int]:
    raw = json.load(open(REACHES_JSON))
    return {int(raw["index"][k]): int(raw["mouse"][k]) for k in raw["index"]}


def neural_mice() -> set[str]:
    """Mouse ids that have a neural .mat (the 8-mouse comparison set)."""
    return {re.search(r"mouse_(\d+)_neural", p.name).group(1)
            for p in MAT_DIR.glob("mouse_*_neural.mat")}


# ---------------------------------------------------------------------------
# Per-reach feature/label construction (one SimulationResults reach)
# ---------------------------------------------------------------------------

def build_reach_arrays(sto_path: Path, csv_path: Path):
    """
    Return (X, y, kin) float32 arrays for one reach, or None if unusable.

      X   (T, 18) : angles + speeds + hand + elbow      -- model input
      y   (T, 21) : muscle activations                  -- model target
      kin (T, 18) : full network input (angles + speeds + hand + elbow)
                    used for the rotation-metric comparison ("their kinematics"
                    = the exact kinematic input fed to each architecture)
    """
    try:
        sto = parse_sto(sto_path)
        csv = parse_csv(csv_path)
    except Exception:
        return None

    angle_cols, speed_cols, act_cols = classify_columns(sto)
    if not (angle_cols and speed_cols and act_cols):
        return None
    if "handm_x" not in csv or "elbow_x" not in csv:
        return None

    T = min(len(sto["time"]), len(csv["time"]))
    if T < 6:
        return None

    def arr(d, cols):
        return np.stack([d[c][:T] for c in cols], axis=1)

    angles = arr(sto, angle_cols)
    speeds = arr(sto, speed_cols)
    acts   = arr(sto, act_cols)
    hand   = np.stack([csv["handm_x"][:T], csv["handm_y"][:T], csv["handm_z"][:T]], axis=1)
    elbow  = np.stack([csv["elbow_x"][:T], csv["elbow_y"][:T], csv["elbow_z"][:T]], axis=1)

    if acts.max() < ACT_MIN:          # degenerate / non-converged solution
        return None

    X   = np.concatenate([angles, speeds, hand, elbow], axis=1).astype(np.float32)
    y   = acts.astype(np.float32)
    kin = X.copy()   # full 18-dim input = "their kinematics" for the comparison
    return X, y, kin


def _reach_paths():
    """Yield (gid, sto_path, csv_path) for every reach with both files present."""
    for sto in SIM_DIR.glob("*/muscle_solution_*.sto"):
        gid = int(sto.stem.split("_")[-1])
        csv = sto.parent / f"muscle_kinematics_{gid}.csv"
        if csv.exists():
            yield gid, sto, csv


def load_reaches_by_mouse(keep_mice: set[str] | None = None):
    """
    Returns {mouse_id(str): {gid(int): (X, y, kin)}} for all usable reaches.
    If keep_mice is given, only those mice are loaded.
    """
    idx_to_mouse = load_idx_to_mouse()
    out: dict[str, dict[int, tuple]] = defaultdict(dict)
    for gid, sto, csv in _reach_paths():
        if gid not in idx_to_mouse:
            continue
        mouse = str(idx_to_mouse[gid])
        if keep_mice is not None and mouse not in keep_mice:
            continue
        res = build_reach_arrays(sto, csv)
        if res is not None:
            out[mouse][gid] = res
    return dict(out)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class MuscleRNN(nn.Module):
    """GRU encoder + MLP head. Hidden analog = last-layer GRU hidden states."""

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.GRU(
            input_size, HIDDEN_SIZE, NUM_LAYERS,
            batch_first=True, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE // 2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_SIZE // 2, output_size),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out)

    @torch.no_grad()
    def hidden_states(self, x):
        """x: (1, T, F) -> (T, HIDDEN_SIZE) last-layer GRU hidden states."""
        out, _ = self.rnn(x)
        return out.squeeze(0)


class MuscleGRULinear(nn.Module):
    """
    GRU with a single linear readout instead of MuscleRNN's MLP head.

    Control for a confound in the original RNN-vs-MLP comparison: MuscleRNN
    contains an MLP head, so any difference between it and MuscleMLP could come
    from the head rather than from recurrence. This keeps the cell and drops the
    head. Hidden analog = last-layer GRU hidden states, as in MuscleRNN.
    """

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.GRU(
            input_size, HIDDEN_SIZE, NUM_LAYERS,
            batch_first=True, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
        )
        self.out = nn.Linear(HIDDEN_SIZE, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return torch.sigmoid(self.out(out))

    @torch.no_grad()
    def hidden_states(self, x):
        """x: (1, T, F) -> (T, HIDDEN_SIZE) last-layer GRU hidden states."""
        out, _ = self.rnn(x)
        return out.squeeze(0)


class MuscleLSTM(nn.Module):
    """
    LSTM with a single linear readout -- MuscleGRULinear with the GRU cell
    swapped for an LSTM cell. Tests whether the GRU's advantage over the
    vanilla RNN is about gating in general. Hidden analog = last-layer LSTM
    hidden states h (not the cell state c).
    """

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size, HIDDEN_SIZE, NUM_LAYERS,
            batch_first=True, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
        )
        self.out = nn.Linear(HIDDEN_SIZE, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return torch.sigmoid(self.out(out))

    @torch.no_grad()
    def hidden_states(self, x):
        """x: (1, T, F) -> (T, HIDDEN_SIZE) last-layer LSTM hidden states."""
        out, _ = self.rnn(x)
        return out.squeeze(0)


class MusclePureRNN(nn.Module):
    """
    Vanilla tanh RNN with a single linear readout -- no gating, no MLP head.

    The most literal "pure RNN": if the rotational structure in the GRU's hidden
    state survives here, it is a property of recurrence rather than of gating.
    Hidden analog = last-layer RNN hidden states.
    """

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.RNN(
            input_size, HIDDEN_SIZE, NUM_LAYERS, nonlinearity="tanh",
            batch_first=True, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
        )
        self.out = nn.Linear(HIDDEN_SIZE, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return torch.sigmoid(self.out(out))

    @torch.no_grad()
    def hidden_states(self, x):
        """x: (1, T, F) -> (T, HIDDEN_SIZE) last-layer RNN hidden states."""
        out, _ = self.rnn(x)
        return out.squeeze(0)


class MuscleMLP(nn.Module):
    """
    Per-timestep MLP (no recurrence). Two Tanh hidden layers of width
    HIDDEN_SIZE; the second hidden layer's activations are the neural analog.
    """

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(HIDDEN_SIZE, output_size)

    def _hidden(self, x):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return h

    def forward(self, x):
        h = self._hidden(x)
        return torch.sigmoid(self.out(self.drop(h)))

    @torch.no_grad()
    def hidden_states(self, x):
        """x: (1, T, F) or (T, F) -> (T, HIDDEN_SIZE) second hidden layer."""
        if x.dim() == 3:
            x = x.squeeze(0)
        return self._hidden(x)
