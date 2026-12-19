"""
arch_seeds.py
=============
Retrain every architecture across several seeds on the fixed v2 split.

Two things this gives:

  1  a better model. Seeds differ; taking the best of N is a legitimate way to
     improve test MSE, and the spread says how much room there was.

  2  a seed noise floor. Everything downstream -- the rotation metrics, the
     M1 correlations -- is computed from one particular set of weights. Until we
     know how much those quantities move between seeds that solve the task
     equally well, we cannot tell a finding from a draw in weight space.

The train/val/test split is held fixed (the one in arch_train_v2.json) so test
MSE is comparable across seeds. The seed controls weight initialisation and
batch shuffling only.

Outputs:
    arch_{tag}_seed{N}.pt      every model
    arch_{tag}_best.pt         the best seed per architecture, by val MSE
    arch_seeds.json            test/val MSE for every (architecture, seed)

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_seeds.py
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

from arch_common import (
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, MuscleLSTM, DEVICE,
    MuscleLeakyRNN, MuscleLeakyRNN20, MuscleLeakyRNN100, MuscleOrthoRNN,
    load_reaches_by_mouse, neural_mice,
)

HERE = Path(__file__).parent
DEFAULT_SEEDS = [42, 1, 7, 123, 2024]
# extra seeds appended when a larger sweep is asked for; the first five are kept
# so their existing checkpoints are reused rather than retrained
EXTRA_SEEDS = [3, 11, 17, 23, 31, 47, 59, 67, 71, 89,
               97, 101, 211, 307, 401]
LR = 1e-3
BATCH_SEQ, BATCH_FLAT = 16, 256
EPOCHS_SEQ, EPOCHS_FLAT = 600, 150
PATIENCE = 40
ARCHS = [("rnn", MuscleRNN, True), ("gru_linear", MuscleGRULinear, True),
         ("pure_rnn", MusclePureRNN, True), ("mlp", MuscleMLP, False)]
OUT = HERE / "arch_seeds.json"
EXTRA = {"lstm": (MuscleLSTM, True), "leaky_rnn": (MuscleLeakyRNN, True),
         "leaky_rnn20": (MuscleLeakyRNN20, True), "leaky_rnn100": (MuscleLeakyRNN100, True),
         "ortho_rnn": (MuscleOrthoRNN, True)}       # opt-in via --archs; written to arch_seeds_{archs}.json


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=len(DEFAULT_SEEDS),
                    help="how many seeds in total (existing checkpoints reused)")
    ap.add_argument("--archs", default=None, help="e.g. lstm; leaves arch_seeds.json untouched")
    a = ap.parse_args()
    global ARCHS, OUT
    if a.archs:
        pool = {**{t: (c, s) for t, c, s in ARCHS}, **EXTRA}
        ARCHS = [(t, *pool[t]) for t in a.archs.split(",")]
        OUT = HERE / f"arch_seeds_{a.archs.replace(',', '_')}.json"
    seeds = (DEFAULT_SEEDS + EXTRA_SEEDS)[:a.n_seeds]
    globals()["SEEDS"] = seeds
    print(f"{len(seeds)} seeds: {seeds}")

    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in by_mouse.values() for g, v in d.items()}

    part = {}
    for name in ("train", "val", "test"):
        gids = [g for g in meta["split"][name] if g in look]
        part[name] = (
            np.stack([scaler.transform(look[g][0]).astype(np.float32) for g in gids]),
            np.stack([look[g][1] for g in gids]))
    in_sz = part["train"][0].shape[-1]
    out_sz = part["train"][1].shape[-1]
    print(f"fixed split: " + ", ".join(f"{k} {len(v[1])}" for k, v in part.items()))
    print(f"{len(SEEDS)} seeds x {len(ARCHS)} architectures = "
          f"{len(SEEDS) * len(ARCHS)} models\n")

    def loader(name, seq, shuffle, gen=None):
        X, y = part[name]
        if not seq:
            X, y = X.reshape(-1, X.shape[-1]), y.reshape(-1, y.shape[-1])
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=BATCH_SEQ if seq else BATCH_FLAT,
                          shuffle=shuffle, generator=gen)

    crit = nn.MSELoss()
    results = {}
    for tag, cls, is_seq in ARCHS:
        epochs = EPOCHS_SEQ if is_seq else EPOCHS_FLAT
        va = loader("val", is_seq, False)
        te = loader("test", is_seq, False)
        results[tag] = {}
        for seed in SEEDS:
            ckpt_exists = (HERE / f"arch_{tag}_seed{seed}.pt").exists()
            g = torch.Generator().manual_seed(seed)
            tr = loader("train", is_seq, True, g)
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = cls(in_sz, out_sz).to(DEVICE)
            optim = torch.optim.Adam(model.parameters(), lr=LR)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim, patience=PATIENCE, factor=0.5)
            ckpt = HERE / f"arch_{tag}_seed{seed}.pt"
            if not ckpt_exists:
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
            # recompute val from the checkpoint so a reused one reports properly
            best = run_epoch(model, va, None, crit, False)
            t = run_epoch(model, te, None, crit, False)
            results[tag][str(seed)] = {"val": best, "test": t,
                                       "reused": ckpt_exists}
            print(f"  {tag:11s} seed {seed:>5}  val {best:.5f}  test {t:.5f}"
                  + ("  (reused)" if ckpt_exists else ""))
        # promote the best seed by VAL (never by test)
        bs = min(results[tag], key=lambda s: results[tag][s]["val"])
        import shutil
        shutil.copyfile(HERE / f"arch_{tag}_seed{bs}.pt",
                        HERE / f"arch_{tag}_best.pt")
        results[tag]["best_seed"] = bs
        print(f"  -> best seed {bs} -> arch_{tag}_best.pt\n")

    print("=" * 74)
    print(f"  {'architecture':13s}{'test: best':>12}{'mean':>10}{'sd':>9}"
          f"{'spread':>10}{'v2 (seed 42)':>14}")
    for tag, _, _ in ARCHS:
        ts = [results[tag][str(s)]["test"] for s in SEEDS]
        print(f"  {tag:13s}{min(ts):12.5f}{np.mean(ts):10.5f}{np.std(ts):9.5f}"
              f"{max(ts) - min(ts):10.5f}{results[tag]['42']['test']:14.5f}")
    print()
    print("'spread' is the test-MSE range across seeds. Any downstream quantity")
    print("that moves more than this between two models is moving for reasons")
    print("other than how well the task was learned.")
    json.dump({"seeds": SEEDS, "results": results}, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
