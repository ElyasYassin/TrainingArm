"""
arch_capacity.py
================
Build a real task-accuracy axis, so "does a better model of the muscles look
more like M1?" can be tested instead of assumed.

The 20-seed sweep cannot answer it: those networks span only 3-15% in test MSE,
which is far too narrow to detect a performance -> similarity trend. This script
produces networks that differ in accuracy by a large factor, along two axes that
fail in different ways:

    capacity   hidden width in {8, 16, 32, 64, 128, 256}, trained to
               convergence with the same schedule. A narrow network is a
               genuinely worse model of the muscle activity, not a broken one.

    training   width fixed at 128, snapshots taken at epochs
               {1, 2, 4, 8, 16, 32, 64, 128, 256, final}. Same architecture
               throughout, so hidden dimensionality is constant and only the
               degree of fit changes.

Both axes matter because they can dissociate: capacity changes what the network
CAN represent, training time changes how much of the task it has learned.

Everything else is held identical to arch_seeds.py -- the same fixed v2 split
(arch_train_v2.json), the same scaler (arch_scaler_v2.pkl), the same optimiser,
LR, batch sizes, patience and seed -- so these models are directly comparable to
the 20-seed population.

NOTE the floor on width: the rotation pipeline reduces to 6 PCs
(_jpca_preprocess num_pcs=6), so a hidden state narrower than 6 cannot be
analysed. 8 is the smallest width included.

Outputs:
    arch_cap_{tag}_w{width}.pt     capacity-axis checkpoints
    arch_cap_{tag}_ep{n}.pt        training-axis snapshots
    arch_capacity.json             val/test MSE for every model

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_capacity.py
      (--archs / --widths to narrow the sweep)
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import arch_common
from arch_common import (
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_seeds import run_epoch, LR, BATCH_SEQ, BATCH_FLAT, PATIENCE

HERE = Path(__file__).parent
SEED = 42                       # fixed: this sweep varies capacity, not init
WIDTHS = [8, 16, 32, 64, 128, 256]
EPOCH_LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256]
EPOCHS_SEQ, EPOCHS_FLAT = 600, 150
ARCHS = [("rnn", MuscleRNN, True), ("gru_linear", MuscleGRULinear, True),
         ("pure_rnn", MusclePureRNN, True), ("mlp", MuscleMLP, False)]
OUT = HERE / "arch_capacity.json"


def build_data():
    """The exact split and scaler arch_seeds.py used."""
    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in by_mouse.values() for g, v in d.items()}
    part = {}
    for name in ("train", "val", "test"):
        gids = [g for g in meta["split"][name] if g in look]
        part[name] = (
            np.stack([scaler.transform(look[g][0]).astype(np.float32)
                      for g in gids]),
            np.stack([look[g][1] for g in gids]))
    return part


def make_loader(part, name, seq, shuffle, gen=None):
    X, y = part[name]
    if not seq:
        X, y = X.reshape(-1, X.shape[-1]), y.reshape(-1, y.shape[-1])
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=BATCH_SEQ if seq else BATCH_FLAT,
                      shuffle=shuffle, generator=gen)


def fresh(cls, width, in_sz, out_sz):
    """Construct at a given hidden width.

    The model classes read HIDDEN_SIZE from arch_common's globals at __init__,
    so setting it here is what actually changes the width.
    """
    prev = arch_common.HIDDEN_SIZE
    arch_common.HIDDEN_SIZE = width
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = cls(in_sz, out_sz).to(DEVICE)
    finally:
        arch_common.HIDDEN_SIZE = prev
    return model


def evaluate(model, va, te, crit):
    model.eval()
    return (run_epoch(model, va, None, crit, False),
            run_epoch(model, te, None, crit, False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="*", default=[t for t, _, _ in ARCHS])
    ap.add_argument("--widths", nargs="*", type=int, default=WIDTHS)
    ap.add_argument("--skip-epoch-axis", action="store_true")
    a = ap.parse_args()

    part = build_data()
    in_sz = part["train"][0].shape[-1]
    out_sz = part["train"][1].shape[-1]
    crit = nn.MSELoss()
    print(f"Device: {DEVICE}")
    print("split: " + ", ".join(f"{k} {len(v[1])}" for k, v in part.items()))
    print(f"widths {a.widths}   epoch ladder {EPOCH_LADDER}\n")

    results = {"capacity": {}, "training": {}}

    for tag, cls, is_seq in ARCHS:
        if tag not in a.archs:
            continue
        epochs = EPOCHS_SEQ if is_seq else EPOCHS_FLAT
        va = make_loader(part, "val", is_seq, False)
        te = make_loader(part, "test", is_seq, False)

        # ---- capacity axis: width, trained to convergence -------------------
        results["capacity"][tag] = {}
        for w in a.widths:
            ckpt = HERE / f"arch_cap_{tag}_w{w}.pt"
            model = fresh(cls, w, in_sz, out_sz)
            if ckpt.exists():
                model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                                 weights_only=True))
                reused = True
            else:
                g = torch.Generator().manual_seed(SEED)
                tr = make_loader(part, "train", is_seq, True, g)
                optim = torch.optim.Adam(model.parameters(), lr=LR)
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optim, patience=PATIENCE, factor=0.5)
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
                reused = False
            v, t = evaluate(model, va, te, crit)
            results["capacity"][tag][str(w)] = {
                "val": v, "test": t, "width": w, "reused": reused}
            print(f"  {tag:11s} width {w:>4}  val {v:.5f}  test {t:.5f}"
                  + ("  (reused)" if reused else ""))

        # ---- training axis: width 128, snapshots along the way --------------
        if a.skip_epoch_axis:
            continue
        results["training"][tag] = {}
        want = [e for e in EPOCH_LADDER if e <= epochs] + [epochs]
        missing = [e for e in want
                   if not (HERE / f"arch_cap_{tag}_ep{e}.pt").exists()]
        if missing:
            model = fresh(cls, 128, in_sz, out_sz)
            g = torch.Generator().manual_seed(SEED)
            tr = make_loader(part, "train", is_seq, True, g)
            optim = torch.optim.Adam(model.parameters(), lr=LR)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim, patience=PATIENCE, factor=0.5)
            for ep in range(1, epochs + 1):
                run_epoch(model, tr, optim, crit, True)
                v = run_epoch(model, va, None, crit, False)
                sched.step(v)
                if ep in want:
                    torch.save(model.state_dict(),
                               HERE / f"arch_cap_{tag}_ep{ep}.pt")
        for e in want:
            model = fresh(cls, 128, in_sz, out_sz)
            model.load_state_dict(torch.load(
                HERE / f"arch_cap_{tag}_ep{e}.pt",
                map_location=DEVICE, weights_only=True))
            v, t = evaluate(model, va, te, crit)
            results["training"][tag][str(e)] = {
                "val": v, "test": t, "epochs": e, "width": 128}
            print(f"  {tag:11s} epoch {e:>4}  val {v:.5f}  test {t:.5f}")
        print()

    json.dump({"seed": SEED, "widths": a.widths,
               "epoch_ladder": EPOCH_LADDER, "results": results},
              open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")

    # ---- how much accuracy range did we actually buy? ----------------------
    print(f"\n{'='*70}\naccuracy range achieved (test MSE)\n{'='*70}")
    for axis in ("capacity", "training"):
        for tag, d in results[axis].items():
            if not d:
                continue
            ts = [v["test"] for v in d.values()]
            print(f"  {axis:9s} {tag:11s} {min(ts):.5f} - {max(ts):.5f}"
                  f"   = {max(ts)/min(ts):.1f}x")
    print("\n(the 20-seed sweep spans only 1.03-1.15x; anything above ~2x "
          "gives real leverage)")


if __name__ == "__main__":
    main()
