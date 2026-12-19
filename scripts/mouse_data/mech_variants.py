"""
mech_variants.py -- network variants that isolate WHY the GRU tracks M1 across mice and the LSTM
does not (2026-12-03 overnight). All: 2 layers x 128 units, dropout 0.2 between layers, single
linear readout + sigmoid (as GRU+lin / LSTM / vanilla), so they compare directly with gru_linear.
`.rnn(x)` returns (last-layer outputs (B, T, H), None), a drop-in for paper13_analysis.run_net.

  gru_fixz    GRU whose update gate z is a learned per-unit CONSTANT, sigmoid(c) (input-independent):
              keeps learned per-unit timescales, removes input-dependent update gating. Reset gate normal.
  gru_nor     GRU with the reset gate removed (r = 1); update gate normal.
  gru_nogate  both: z = sigmoid(c) per unit, r = 1 -> a leaky RNN with learned per-unit timescales.
  lstm_cap    LSTM whose forget gate is capped: f = FMAX * sigmoid(.), FMAX = 0.9 -> memory of the
              cell <= -dt/ln(0.9) ~ 9.5 steps ~ 45 ms at the 4.762 ms step (GRU-like). Input / output
              gates normal.
  lstm_cap8   same with FMAX = 0.8 (~ 21 ms).
Parameterisation of the gates follows PyTorch (same initialisation range U(-1/sqrt(H), 1/sqrt(H))).
"""
import math
from typing import List

import torch
import torch.nn as nn

from arch_common import HIDDEN_SIZE, NUM_LAYERS, DROPOUT


@torch.jit.script
def _gru_layer(x: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor, b_ih: torch.Tensor, b_hh: torch.Tensor,
               cz: torch.Tensor, fix_z: bool, no_r: bool) -> torch.Tensor:
    H = w_hh.shape[1]
    xi = torch.matmul(x, w_ih.t()) + b_ih                     # (B, T, 3H): r, z, n
    h = torch.zeros(x.shape[0], H, dtype=x.dtype, device=x.device)
    zc = torch.sigmoid(cz)
    outs: List[torch.Tensor] = []
    for t in range(x.shape[1]):
        hh = torch.matmul(h, w_hh.t()) + b_hh
        xr, xz, xn = xi[:, t, :H], xi[:, t, H:2 * H], xi[:, t, 2 * H:]
        hr, hz, hn = hh[:, :H], hh[:, H:2 * H], hh[:, 2 * H:]
        if no_r:
            r = torch.ones_like(hr)
        else:
            r = torch.sigmoid(xr + hr)
        if fix_z:
            z = zc.expand_as(hz)
        else:
            z = torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        h = (1.0 - z) * n + z * h
        outs.append(h)
    return torch.stack(outs, 1)


@torch.jit.script
def _lstm_layer(x: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor, b: torch.Tensor, fmax: float) -> torch.Tensor:
    H = w_hh.shape[1]
    xi = torch.matmul(x, w_ih.t()) + b                        # (B, T, 4H): i, f, g, o
    h = torch.zeros(x.shape[0], H, dtype=x.dtype, device=x.device)
    c = torch.zeros_like(h)
    outs: List[torch.Tensor] = []
    for t in range(x.shape[1]):
        g_ = xi[:, t] + torch.matmul(h, w_hh.t())
        i = torch.sigmoid(g_[:, :H])
        if fmax < 0.0:                    # coupled input-forget gate (GRU update rule): f = 1 - i
            f = 1.0 - i
        else:
            f = fmax * torch.sigmoid(g_[:, H:2 * H])
        g = torch.tanh(g_[:, 2 * H:3 * H])
        if fmax < -1.5:                   # no output gate
            o = torch.ones_like(g)
        else:
            o = torch.sigmoid(g_[:, 3 * H:])
        c = f * c + i * g
        h = o * torch.tanh(c)
        outs.append(h)
    return torch.stack(outs, 1)


class _Stack(nn.Module):
    def __init__(self, input_size, hidden, layers, kind, fix_z=False, no_r=False, fmax=1.0, dropout=DROPOUT):
        super().__init__()
        self.kind, self.fix_z, self.no_r, self.fmax = kind, fix_z, no_r, float(fmax)
        g = 3 if kind == "gru" else 4
        k = 1.0 / math.sqrt(hidden)
        self.w_ih = nn.ParameterList(); self.w_hh = nn.ParameterList()
        self.b_ih = nn.ParameterList(); self.b_hh = nn.ParameterList(); self.cz = nn.ParameterList()
        for li in range(layers):
            n_in = input_size if li == 0 else hidden
            self.w_ih.append(nn.Parameter(torch.empty(g * hidden, n_in).uniform_(-k, k)))
            self.w_hh.append(nn.Parameter(torch.empty(g * hidden, hidden).uniform_(-k, k)))
            self.b_ih.append(nn.Parameter(torch.empty(g * hidden).uniform_(-k, k)))
            self.b_hh.append(nn.Parameter(torch.empty(g * hidden).uniform_(-k, k)))
            self.cz.append(nn.Parameter(torch.empty(hidden).uniform_(-k, k)))
        self.drop = nn.Dropout(dropout if layers > 1 else 0.0)
        self.layers = layers

    def forward(self, x):
        inp = x
        for li in range(self.layers):
            if self.kind == "gru":
                inp = _gru_layer(inp, self.w_ih[li], self.w_hh[li], self.b_ih[li], self.b_hh[li], self.cz[li],
                                 self.fix_z, self.no_r)
            else:
                inp = _lstm_layer(inp, self.w_ih[li], self.w_hh[li], self.b_ih[li] + self.b_hh[li], self.fmax)
            if li < self.layers - 1:
                inp = self.drop(inp)
        return inp, None


class _Muscle(nn.Module):
    KIND, FIX_Z, NO_R, FMAX = "gru", False, False, 1.0

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.rnn = _Stack(input_size, HIDDEN_SIZE, NUM_LAYERS, self.KIND, self.FIX_Z, self.NO_R, self.FMAX)
        self.out = nn.Linear(HIDDEN_SIZE, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return torch.sigmoid(self.out(out))


class GRUFixZ(_Muscle):
    FIX_Z = True


class GRUNoR(_Muscle):
    NO_R = True


class GRUNoGate(_Muscle):
    FIX_Z, NO_R = True, True


class LSTMCap(_Muscle):
    KIND, FMAX = "lstm", 0.9


class LSTMCap8(_Muscle):
    KIND, FMAX = "lstm", 0.8


class GRUPlain(_Muscle):
    """Same custom loop with both gates on -- sanity check that the loop reproduces nn.GRU behaviour."""


class LSTMCoupled(_Muscle):
    """CIFG LSTM: forget = 1 - input, as the GRU update gate couples forgetting and writing."""
    KIND, FMAX = "lstm", -1.0


class LSTMCoupledNoO(_Muscle):
    """CIFG LSTM without output gate (h = tanh(c)): closest LSTM to a GRU."""
    KIND, FMAX = "lstm", -2.0


VARIANTS = {"lstm_cifg": LSTMCoupled, "lstm_cifg_noo": LSTMCoupledNoO, "gru_fixz": GRUFixZ, "gru_nor": GRUNoR, "gru_nogate": GRUNoGate, "lstm_cap": LSTMCap,
            "lstm_cap8": LSTMCap8, "gru_plain": GRUPlain}

# 2026-12-09: vanilla RNN with orthogonal recurrent init (arch_common.MuscleOrthoRNN), kinfix recipe
from arch_common import MuscleOrthoRNN  # noqa: E402
VARIANTS["ortho_rnn"] = MuscleOrthoRNN
