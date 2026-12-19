"""
arch_cue_train.py
=================
CUE-ONLY networks: the muscle time course has to be generated internally.

The kinematics-driven networks (arch_seeds.py) receive the full joint
kinematics at every step, and training_baselines.py showed the map is nearly
instantaneous: a memoryless MLP gets test R^2 0.69, recurrence adds ~0.04. So
nothing forces those networks to have internal dynamics -- their hidden state
follows the input, and trained and untrained networks rotate alike.

Here the input carries NO timing information (cf. Sussillo et al. 2015):

    condition   initial posture (scaled kinematics at reach onset, 18) and
                final posture (scaled kinematics at reach end, 18), held
                constant for the whole trial -- which reach to make
    go cue      1 for GO_WIDTH steps at t = PREP, else 0

    t = 0 .. PREP-1        preparatory period, no loss
    t = PREP .. PREP+T-1   the reach's T muscle-activation targets (MSE)

Any time-varying output after the go cue must come from the network's own
recurrent dynamics. Only recurrent architectures are trained (an MLP cannot
turn a constant input into a time course). Same split, scaler, hidden size,
optimiser, LR schedule and clipping as arch_seeds.py; max EPOCHS with early
stopping after PATIENCE_STOP epochs without validation improvement.

Hidden states for analysis are the movement period only (t >= PREP), the same
physical window as every other system.

--delay-ms D adds DELAYED PROPRIOCEPTIVE FEEDBACK (the middle condition between
kinematics-driven and cue-only): 18 more inputs carrying the scaled joint
kinematics from D ms earlier -- at movement step k the network sees the
kinematics of step k - d (d = round(D / STEP_MS)), and zeros until the first
sample arrives. The feedback is the RECORDED movement (open loop), not the
movement the network's own muscle output would produce. One model step is
STEP_MS ~ 3.79 ms (89 steps over the 1/3 s window). Files gain "_fb{D}".

Outputs:
    arch_cue{,_fb{D}}_{tag}_seed{N}.pt
    arch_cue{,_fb{D}}_seeds.json   val/test MSE and R^2 per (architecture, seed)

--no-cue (with --delay-ms D) drops the cue entirely: the ONLY input is the
continuous joint kinematics delayed by D ms -- the original kinematics-driven
task with the input arriving late, so the network must predict the muscles D ms
ahead of what it senses. The prep period is kept (input all zeros there) so the
movement window and hidden-state readout match the cue conditions. The
feedforward MLP is allowed here (it can map a time-varying input). Files are
named "fb{D}only".

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_cue_train.py [--n-seeds 5] [--archs rnn,gru_linear,pure_rnn] [--delay-ms 50] [--no-cue]
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from arch_common import (
    MuscleRNN, MuscleGRULinear, MusclePureRNN, MuscleMLP, MuscleLSTM, DEVICE,
    MuscleLeakyRNN, MuscleLeakyRNN20, MuscleLeakyRNN100, MuscleOrthoRNN, MuscleMLPSmooth, MuscleMLPSmooth50,
    load_reaches_by_mouse, neural_mice,
)

HERE = Path(__file__).parent
SEEDS_ALL = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCHS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN}
ARCHS_EXTRA = {"lstm": MuscleLSTM, "leaky_rnn": MuscleLeakyRNN, "leaky_rnn20": MuscleLeakyRNN20,
               "leaky_rnn100": MuscleLeakyRNN100, "ortho_rnn": MuscleOrthoRNN,
               "mlp_smooth20": MuscleMLPSmooth, "mlp_smooth50": MuscleMLPSmooth50}                  # opt-in via --archs lstm
ARCHS_NOCUE = {**ARCHS, "mlp": MuscleMLP}
PREP, GO_WIDTH = 20, 3
STEP_MS = (50.0 / 150.0) / 88 * 1000      # 1/3 s window over 89 samples ~ 3.79 ms
LR, BATCH, EPOCHS, PATIENCE_LR, PATIENCE_STOP = 1e-3, 16, 600, 40, 100


def delay_steps(delay_ms):
    return None if delay_ms is None else max(0, int(round(delay_ms / STEP_MS)))


def tag_of(delay_ms, no_cue=False):
    if no_cue:
        return f"fb{int(delay_ms)}only"
    return "cue" if delay_ms is None else f"cue_fb{int(delay_ms)}"


def delayed_only_inputs(X, delay_ms):
    """(n, T, F) -> (n, PREP+T, F): kinematics of movement step k - d at step
    PREP + k, zeros before (and during prep). No cue of any kind."""
    n, T, F = X.shape
    d = delay_steps(delay_ms)
    U = np.zeros((n, PREP + T, F), np.float32)
    if d < T:
        U[:, PREP + d:] = X[:, :T - d]
    return U


def cue_inputs(X, delay_ms=None):
    """(n, T, F) scaled kinematics -> (n, PREP+T, 2F+1 [+F]) inputs.

    Columns: start posture (F), end posture (F), go cue (1), and with a delay
    the feedback block (F): kinematics of movement step k - d at step PREP + k."""
    n, T, F = X.shape
    d = delay_steps(delay_ms)
    cond = np.concatenate([X[:, 0], X[:, -1]], -1)                 # (n, 2F)
    U = np.zeros((n, PREP + T, 2 * F + 1 + (0 if d is None else F)), np.float32)
    U[:, :, :2 * F] = cond[:, None, :]
    U[:, PREP:PREP + GO_WIDTH, 2 * F] = 1.0
    if d is not None and d < T:
        U[:, PREP + d:, 2 * F + 1:] = X[:, :T - d]
    return U


def load_split(delay_ms=None, no_cue=False):
    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in bm.values() for g, v in d.items()}
    part = {}
    for name in ("train", "val", "test"):
        gids = [g for g in meta["split"][name] if g in look]
        X = np.stack([scaler.transform(look[g][0]).astype(np.float32) for g in gids])
        Y = np.stack([look[g][1] for g in gids]).astype(np.float32)
        part[name] = ((delayed_only_inputs(X, delay_ms) if no_cue
                       else cue_inputs(X, delay_ms)), Y)
    return part


def masked_loss(model, U, Y, crit):
    return crit(model(U)[:, PREP:], Y)


def evaluate(model, U, Y, crit):
    model.eval()
    with torch.no_grad():
        return masked_loss(model, U, Y, crit).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--archs", default=",".join(ARCHS))
    ap.add_argument("--no-cue", action="store_true",
                    help="input = delayed kinematics only (requires --delay-ms)")
    ap.add_argument("--delay-ms", type=float, default=None,
                    help="add kinematic feedback delayed by this many ms")
    a = ap.parse_args()
    if a.no_cue and a.delay_ms is None:
        ap.error("--no-cue needs --delay-ms")
    name = tag_of(a.delay_ms, a.no_cue)
    archset = {**(ARCHS_NOCUE if a.no_cue else ARCHS), **ARCHS_EXTRA}
    out = HERE / f"arch_{name}_seeds.json"
    seeds = SEEDS_ALL[:a.n_seeds]
    archs = a.archs.split(",")

    part = load_split(a.delay_ms, a.no_cue)
    Utr, Ytr = (torch.from_numpy(v) for v in part["train"])
    Uva, Yva = (torch.from_numpy(v).to(DEVICE) for v in part["val"])
    Ute, Yte = (torch.from_numpy(v).to(DEVICE) for v in part["test"])
    in_sz, out_sz = Utr.shape[-1], Ytr.shape[-1]
    mu = Ytr.reshape(-1, out_sz).mean(0).to(DEVICE)
    var_te = float(((Yte - mu) ** 2).mean())
    print(f"{name}: {in_sz} inputs ("
          + ("" if a.no_cue else "posture x2 + go")
          + ("" if a.delay_ms is None else
             f"{'' if a.no_cue else ' + '}kinematics delayed {a.delay_ms:g} ms = "
             f"{delay_steps(a.delay_ms)} steps")
          + "), "
          f"{out_sz} muscles, prep {PREP} + {Ytr.shape[1]} steps · "
          f"train {len(Utr)} / val {len(Uva)} / test {len(Ute)} · {DEVICE}\n")

    res = json.load(open(out)) if out.exists() else {}
    crit = nn.MSELoss()
    for tag in archs:
        cls = archset[tag]
        res.setdefault(tag, {})
        for s in seeds:
            ckpt = HERE / f"arch_{name}_{tag}_seed{s}.pt"
            torch.manual_seed(s)
            np.random.seed(s)
            model = cls(in_sz, out_sz).to(DEVICE)
            t0 = time.time()
            if not ckpt.exists():
                g = torch.Generator().manual_seed(s)
                tr = DataLoader(TensorDataset(Utr, Ytr), batch_size=BATCH,
                                shuffle=True, generator=g)
                opt = torch.optim.Adam(model.parameters(), lr=LR)
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    opt, patience=PATIENCE_LR, factor=0.5)
                best, since = float("inf"), 0
                for ep in range(1, EPOCHS + 1):
                    model.train()
                    for ub, yb in tr:
                        ub, yb = ub.to(DEVICE), yb.to(DEVICE)
                        opt.zero_grad()
                        loss = masked_loss(model, ub, yb, crit)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    v = evaluate(model, Uva, Yva, crit)
                    sched.step(v)
                    if v < best:
                        best, since = v, 0
                        torch.save(model.state_dict(), ckpt)
                    else:
                        since += 1
                    if ep % 50 == 0:
                        print(f"      {tag} seed {s} ep {ep:3d}  val {v:.5f}  best {best:.5f}"
                              f"  ({time.time() - t0:.0f}s)")
                    if since >= PATIENCE_STOP:
                        break
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
            v = evaluate(model, Uva, Yva, crit)
            t = evaluate(model, Ute, Yte, crit)
            res[tag][str(s)] = {"val": v, "test": t, "test_r2": 1 - t / var_te,
                                "seconds": round(time.time() - t0)}
            print(f"  {tag:11s} seed {s:>5}  val {v:.5f}  test {t:.5f}  "
                  f"test R2 {1 - t / var_te:.3f}  ({time.time() - t0:.0f}s)")
            json.dump(res, out.open("w"), indent=1)
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
