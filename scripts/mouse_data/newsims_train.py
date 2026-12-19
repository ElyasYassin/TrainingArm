"""
newsims_train.py
================
Retrain the delayed-feedback networks (arch_cue_train.py --no-cue --delay-ms D) on
the 2026-11-06 OpenSim delivery (cortical_data_jesse_11626), 13 mice, all reaches.
Nothing in the existing checkpoints / jsons is touched: everything goes to
newsims_ckpt/.

Same as arch_cue_train.py (classes, PREP, loss, optimiser, LR schedule, clipping,
early stopping, seeds) except:
  data      new solutions, mice = delivered minus M49 (broken) and M159 (excluded)
  reaches   ALL simulated reaches (the 375 new ones are not yet quality-screened)
  split     reaches of the old legacy seed-42 split (arch_train_v2.json
            "split_legacy_all409") keep their part; every other reach is split
            per mouse 70/15/15 with seed 42 -> newsims_ckpt/split.json
  scaler    StandardScaler on the train reaches -> newsims_ckpt/scaler.pkl
  step      the new solutions have 71 rows over the 1/3 s window, so one step is
            (1/3 s)/70 = 4.762 ms (old: 3.79 ms over 89 rows); delay_steps is
            recomputed with it: 50 ms -> 10 steps (47.6 ms), 100 ms -> 21 (100 ms)

--reviewed: train/val/test restricted to the frame-reviewed screen
(reachQuality_reviewed.csv), same split assignment, separate folder newsims_ckpt_reviewed/.
--feedback proprio|kinprop: reviewed reaches, delayed feedback = simulated fiber length +
velocity + tendon force (63) instead of / plus the 18 kinematics -> newsims_ckpt_fb_{name}/.
--newonly: as --reviewed but only the 7 new mice (166 168 203 273-276) -> newsims_ckpt_newonly/.

Outputs: newsims_ckpt/arch_fb{D}only_{tag}_seed{s}.pt, newsims_ckpt/arch_fb{D}only_seeds.json
Run:     cd scripts/mouse_data && conda run -n myosuite python newsims_train.py --delay-ms 50 [--n-seeds 20] [--archs rnn,gru_linear,lstm,pure_rnn,mlp]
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import arch_common
import arch_cue_train as ACT
from arch_common import DEVICE, load_idx_to_mouse

HERE = Path(__file__).parent
NEW = HERE / "cortical_data_jesse_11626"
_argv = __import__("sys").argv
# --feedback proprio | kinprop: the delayed feedback is the simulated proprioception
# (fiber length + velocity = spindle-like, 42; tendon force = Golgi-like, 21) instead of
# (proprio), fiber only = spindle-like, no tendon force (fiber), or in addition to
# (kinprop) the 18 kinematics. Implies --reviewed.
FEEDBACK = _argv[_argv.index("--feedback") + 1] if "--feedback" in _argv else "kin"
NEWONLY = "--newonly" in _argv      # reviewed reaches of the 7 new mice only
REVIEWED = "--reviewed" in _argv or NEWONLY or FEEDBACK != "kin"
NEW7 = {166, 168, 203, 273, 274, 275, 276}
CK = HERE / ("newsims_ckpt_newonly" if NEWONLY else f"newsims_ckpt_fb_{FEEDBACK}" if FEEDBACK != "kin"
             else "newsims_ckpt_reviewed" if REVIEWED else "newsims_ckpt")


def apply_feedback(bm, mode=None):
    """Replace each reach's input block X (tuple element 0) by the proprioceptive signals."""
    mode = mode or FEEDBACK
    if mode == "kin":
        return bm
    if mode == "kinfix":
        # 18 kinematics minus the channels the solver keeps locked (radius_rot and wrist_angle,
        # angle + speed = cols 4, 5, 10, 11): their ~1e-6 jitter is inflated to unit variance by
        # the scaler and drove the untrained-net M1 correlation (sensory_drivers.py) -> 14 inputs
        keep = [i for i in range(18) if i not in (4, 5, 10, 11)]
        return {m: {g: (v[0][:, keep],) + tuple(v[1:]) for g, v in d.items()} for m, d in bm.items()}
    from new_sims_metrics import proprio
    out = {}
    for m, d in bm.items():
        out[m] = {}
        for g, v in d.items():
            F, Tf = proprio(m, g)
            P = np.hstack([F, Tf])[: v[0].shape[0]]
            X = P if mode == "proprio" else F[: v[0].shape[0]] if mode == "fiber" else np.hstack([v[0], P])
            out[m][g] = (X.astype(np.float64),) + tuple(v[1:])
    return out
DROP = {"49", "159"}
STEP_MS_NEW = (50.0 / 150.0) / 70 * 1000
FRAC = (0.70, 0.15)


def patch():
    """Point the shared loaders at the new delivery and the new time step."""
    arch_common.SIM_DIR = NEW
    ACT.STEP_MS = STEP_MS_NEW
    arch_common.STEP_MS = STEP_MS_NEW          # filtered-input MLP: alpha = dt / tau


def mice13():
    return sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)


def load_reaches():
    patch()
    return apply_feedback(arch_common.load_reaches_by_mouse(keep_mice=set(mice13())))


def make_split(bm):
    f = CK / "split.json"
    if f.exists():
        return json.load(open(f))
    if REVIEWED:
        # same train/val/test assignment as the all-reach nets, restricted to the
        # reaches kept by the frame-reviewed screen (reachQuality_reviewed.csv)
        import pandas as pd
        d = pd.read_csv(HERE / "reachQuality_reviewed.csv")
        if NEWONLY:
            d = d[d.mouse.isin(NEW7)]
        keep = set(d.gid[d.keep == 1].astype(int))
        base = json.load(open(HERE / "newsims_ckpt" / "split.json"))
        meta = {**base, "split": {k: [g for g in v if g in keep] for k, v in base["split"].items()},
                "note": "newsims_ckpt split restricted to reachQuality_reviewed.csv keep == 1"
                        + (", new mice only" if NEWONLY else "")}
        CK.mkdir(exist_ok=True)
        json.dump(meta, open(f, "w"), indent=1)
        print({k: len(v) for k, v in meta["split"].items()})
        return meta
    legacy = json.load(open(HERE / "arch_train_v2.json"))["split_legacy_all409"]
    where = {g: k for k, v in legacy.items() for g in v}
    split = {"train": [], "val": [], "test": []}
    rng = np.random.default_rng(42)
    for m in mice13():
        gids = sorted(bm[m])
        old = [g for g in gids if g in where]
        new = [g for g in gids if g not in where]
        for g in old:
            split[where[g]].append(g)
        new = list(rng.permutation(new))
        a = int(round(FRAC[0] * len(new)))
        b = a + int(round(FRAC[1] * len(new)))
        split["train"] += [int(g) for g in new[:a]]
        split["val"] += [int(g) for g in new[a:b]]
        split["test"] += [int(g) for g in new[b:]]
    meta = {"split": {k: sorted(v) for k, v in split.items()}, "mice": mice13(),
            "source": str(NEW.name), "step_ms": STEP_MS_NEW,
            "note": "all reaches (new ones unscreened); legacy seed-42 parts kept, rest 70/15/15 per mouse, seed 42"}
    CK.mkdir(exist_ok=True)
    json.dump(meta, open(f, "w"), indent=1)
    i2m = load_idx_to_mouse()
    for k, v in meta["split"].items():
        per = {}
        for g in v:
            per[i2m[g]] = per.get(i2m[g], 0) + 1
        print(f"  {k:5s} {len(v):4d}  {dict(sorted(per.items()))}")
    return meta


def get_scaler(bm, meta):
    f = CK / "scaler.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    look = {g: v for d in bm.values() for g, v in d.items()}
    sc = StandardScaler().fit(np.concatenate([look[g][0] for g in meta["split"]["train"]], 0))
    pickle.dump(sc, open(f, "wb"))
    return sc


def load_split(delay_ms):
    bm = load_reaches()
    meta = make_split(bm)
    sc = get_scaler(bm, meta)
    look = {g: v for d in bm.values() for g, v in d.items()}
    T = min(look[g][0].shape[0] for g in look)
    part = {}
    for name in ("train", "val", "test"):
        gids = [g for g in meta["split"][name] if g in look]
        X = np.stack([sc.transform(look[g][0][:T]).astype(np.float32) for g in gids])
        Y = np.stack([look[g][1][:T] for g in gids]).astype(np.float32)
        part[name] = (ACT.delayed_only_inputs(X, delay_ms), Y)
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay-ms", type=float, required=True)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--archs", default="rnn,gru_linear,lstm,pure_rnn,mlp")
    ap.add_argument("--reviewed", action="store_true", help="train on reviewed reaches only -> newsims_ckpt_reviewed/")
    ap.add_argument("--newonly", action="store_true", help="reviewed reaches of the 7 new mice -> newsims_ckpt_newonly/")
    ap.add_argument("--feedback", default="kin", choices=["kin", "proprio", "fiber", "kinprop", "kinfix"],
                    help="feedback signals; proprio/kinprop -> newsims_ckpt_fb_{name}/ (reviewed reaches)")
    a = ap.parse_args()
    CK.mkdir(exist_ok=True)
    name = ACT.tag_of(a.delay_ms, True)
    archset = {**ACT.ARCHS_NOCUE, **ACT.ARCHS_EXTRA}
    out = CK / f"arch_{name}_seeds.json"
    seeds = ACT.SEEDS_ALL[:a.n_seeds]

    part = load_split(a.delay_ms)
    Utr, Ytr = (torch.from_numpy(v) for v in part["train"])
    Uva, Yva = (torch.from_numpy(v).to(DEVICE) for v in part["val"])
    Ute, Yte = (torch.from_numpy(v).to(DEVICE) for v in part["test"])
    in_sz, out_sz = Utr.shape[-1], Ytr.shape[-1]
    mu = Ytr.reshape(-1, out_sz).mean(0).to(DEVICE)
    var_te = float(((Yte - mu) ** 2).mean())
    print(f"{name} (new sims): {in_sz} inputs, delay {a.delay_ms:g} ms = {ACT.delay_steps(a.delay_ms)} steps "
          f"of {ACT.STEP_MS:.3f} ms; {out_sz} muscles, prep {ACT.PREP} + {Ytr.shape[1]} steps; "
          f"train {len(Utr)} / val {len(Uva)} / test {len(Ute)}; {DEVICE}\n", flush=True)

    res = json.load(open(out)) if out.exists() else {}
    res["_meta"] = {"delay_steps": ACT.delay_steps(a.delay_ms), "step_ms": ACT.STEP_MS,
                    "T": int(Ytr.shape[1]), "n": [len(Utr), len(Uva), len(Ute)]}
    crit = nn.MSELoss()
    for tag in a.archs.split(","):
        cls = archset[tag]
        res.setdefault(tag, {})
        for s in seeds:
            ckpt = CK / f"arch_{name}_{tag}_seed{s}.pt"
            torch.manual_seed(s)
            np.random.seed(s)
            model = cls(in_sz, out_sz).to(DEVICE)
            t0 = time.time()
            if not ckpt.exists():
                g = torch.Generator().manual_seed(s)
                tr = DataLoader(TensorDataset(Utr, Ytr), batch_size=ACT.BATCH, shuffle=True, generator=g)
                opt = torch.optim.Adam(model.parameters(), lr=ACT.LR)
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=ACT.PATIENCE_LR, factor=0.5)
                best, since, ep = float("inf"), 0, 0
                for ep in range(1, ACT.EPOCHS + 1):
                    model.train()
                    for ub, yb in tr:
                        ub, yb = ub.to(DEVICE), yb.to(DEVICE)
                        opt.zero_grad()
                        loss = ACT.masked_loss(model, ub, yb, crit)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    v = ACT.evaluate(model, Uva, Yva, crit)
                    sched.step(v)
                    if v < best:
                        best, since = v, 0
                        torch.save(model.state_dict(), ckpt)
                    else:
                        since += 1
                    if since >= ACT.PATIENCE_STOP:
                        break
                res[tag].setdefault(str(s), {})["epochs"] = ep
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
            v = ACT.evaluate(model, Uva, Yva, crit)
            t = ACT.evaluate(model, Ute, Yte, crit)
            res[tag].setdefault(str(s), {}).update(
                {"val": v, "test": t, "test_r2": 1 - t / var_te, "seconds": round(time.time() - t0)})
            print(f"  {tag:11s} seed {s:>5}  val {v:.5f}  test R2 {1 - t / var_te:.3f}  "
                  f"ep {res[tag][str(s)].get('epochs', '-')}  ({time.time() - t0:.0f}s)", flush=True)
            json.dump(res, out.open("w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
