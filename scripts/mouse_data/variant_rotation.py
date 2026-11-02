"""
variant_rotation.py
===================
Put the two new architectures through the same rotation pipeline as the
originals, so the RNN-vs-MLP result can be read against a control that isolates
what actually drives it.

    rnn          GRU + a 2-layer MLP head      (existing)
    gru_linear   GRU + a single linear readout (new)
    pure_rnn     vanilla tanh RNN + linear     (new)
    mlp          per-timestep MLP              (existing)

gru_linear vs rnn isolates the readout head; pure_rnn vs gru_linear isolates
gating. If the original RNN-vs-MLP tangling gap is about recurrence, gru_linear
should sit with rnn; if it was about the MLP head, it should sit with mlp.

Also reports validation MSE for all four on the identical held-out reaches, so
a rotation difference can be checked against how well each model actually solved
the task.

Hidden states are extracted exactly as metric_correlation_report.build_traj does
-- same scaler, same resample to T=50, no z-scoring -- and merged with
traj_by_mouse_aligned.pkl, which is left untouched.

Outputs:
    traj_variants.pkl              per-reach hidden states for the two variants
    variant_rotation.json          per-mouse metrics for all systems + val MSE

Run:  cd scripts/mouse_data && conda run -n myosuite python variant_rotation.py
"""
from __future__ import annotations

import json
import pickle
import statistics as st
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import (                                    # noqa: E402
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_rotation_corr import resample, TIMES, MIN_REACHES  # noqa: E402
from arch_train import SEED, VAL_FRAC                        # noqa: E402
from reach_quality import keep_gids                          # noqa: E402
from rotation_metrics import analyse_data                    # noqa: E402

CKPT = {"rnn": (MuscleRNN, "arch_rnn.pt"),
        "gru_linear": (MuscleGRULinear, "arch_gru_linear.pt"),
        "pure_rnn": (MusclePureRNN, "arch_pure_rnn.pt"),
        "mlp": (MuscleMLP, "arch_mlp.pt")}
NEW = ["gru_linear", "pure_rnn"]
SYSTEMS = ["m1_new", "rnn", "gru_linear", "pure_rnn", "mlp"]
LABEL = {"m1_new": "M1", "rnn": "RNN(GRU+MLP)", "gru_linear": "GRU+linear",
         "pure_rnn": "pure RNN", "mlp": "MLP"}
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
OUT = HERE / "variant_rotation.json"


def sign_p(w, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n)


def main():
    torch.manual_seed(SEED)
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    reaches = [(m, gid, v) for m, d in by_mouse.items() for gid, v in d.items()]
    scaler = pickle.load(open(HERE / "arch_scaler.pkl", "rb"))
    in_sz = scaler.mean_.shape[0]
    out_sz = reaches[0][2][1].shape[1]

    models = {}
    for tag, (cls, fn) in CKPT.items():
        p = HERE / fn
        if not p.exists():
            print(f"  {tag}: {fn} missing - skipped")
            continue
        m = cls(in_sz, out_sz).to(DEVICE)
        m.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
        m.eval()
        models[tag] = m
    print(f"loaded {len(models)} models: {list(models)}")

    # ---- validation MSE on the identical held-out reaches -------------------
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(reaches))
    val_ids = set(perm[:max(1, int(len(reaches) * VAL_FRAC))].tolist())
    val = [reaches[i] for i in range(len(reaches)) if i in val_ids]
    crit = nn.MSELoss(reduction="sum")
    val_mse = {}
    for tag, m in models.items():
        tot = n = 0
        with torch.no_grad():
            for _, _, v in val:
                X = torch.from_numpy(scaler.transform(v[0]).astype(np.float32))
                y = torch.from_numpy(v[1])
                xb = X.unsqueeze(0).to(DEVICE)
                pred = m(xb).squeeze(0).cpu() if tag != "mlp" else m(X.to(DEVICE)).cpu()
                tot += crit(pred, y).item()
                n += y.numel()
        val_mse[tag] = tot / n
    print("\nvalidation MSE on the same %d held-out reaches:" % len(val))
    for tag in CKPT:
        if tag in val_mse:
            print(f"  {LABEL[tag]:14s} {val_mse[tag]:.5f}")

    # ---- hidden-state trajectories for the two new models ------------------
    cache = HERE / "traj_variants.pkl"
    if cache.exists():
        traj_new = pickle.load(open(cache, "rb"))
        print(f"\nreusing {cache.name}")
    else:
        traj_new = {}
        for m, gid, v in reaches:
            xt = torch.from_numpy(
                scaler.transform(v[0]).astype(np.float32)).unsqueeze(0).to(DEVICE)
            rec = {}
            for tag in NEW:
                if tag in models:
                    rec[tag] = resample(models[tag].hidden_states(xt).cpu().numpy())
            if rec:
                traj_new.setdefault(m, {})[gid] = rec
        pickle.dump(traj_new, cache.open("wb"))
        print(f"\nwrote {cache.name}: "
              f"{sum(len(v) for v in traj_new.values())} reaches")

    # ---- merge with the aligned trajectories and run the metrics -----------
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    keep = set(keep_gids())
    rows = []
    print("\nper-mouse metrics, good reaches:")
    for m in sorted(al, key=int):
        gids = [g for g in sorted(al[m]) if g in keep and g in traj_new.get(m, {})]
        if len(gids) < MIN_REACHES:
            continue
        vals = {}
        ok = True
        for sysk in SYSTEMS:
            src = traj_new[m] if sysk in NEW else al[m]
            r = analyse_data({i: src[g][sysk] for i, g in enumerate(gids)}, TIMES)
            if r is None:
                ok = False
                break
            for mk, _ in METRICS:
                vals.setdefault(mk, {})[sysk] = float(r[mk])
        if not ok:
            continue
        rows.append({"mouse": m, "n_reaches": len(gids), "vals": vals})
        print(f"  M{m}: n={len(gids):>3}  "
              + "  ".join(f"{LABEL[s]} {vals['tangling'][s]:>8,.0f}"
                          for s in SYSTEMS))

    # ---- report ------------------------------------------------------------
    n = len(rows)
    print(f"\n{'='*76}\nmedian over {n} mice, good reaches\n{'='*76}")
    print(f"  {'metric':14s}" + "".join(f"{LABEL[s]:>15}" for s in SYSTEMS))
    for mk, lab in METRICS:
        f = ",.0f" if mk == "tangling" else ".3f"
        print(f"  {lab:14s}" + "".join(
            f"{st.median([r['vals'][mk][s] for r in rows]):>15{f}}" for s in SYSTEMS))

    print(f"\n{'='*76}\nis M1 less tangled than each model? (paired, per mouse)\n{'='*76}")
    for s in SYSTEMS[1:]:
        w = sum(1 for r in rows
                if r["vals"]["tangling"]["m1_new"] < r["vals"]["tangling"][s])
        med = st.median([r["vals"]["tangling"][s] / r["vals"]["tangling"]["m1_new"]
                         for r in rows])
        print(f"  M1 < {LABEL[s]:14s} {w}/{n} mice   median {med:5.1f}x   "
              f"sign p={sign_p(w, n):.4f}")

    print(f"\n{'='*76}\nthe control: does the readout head explain the RNN-MLP gap?"
          f"\n{'='*76}")
    for a, b in (("rnn", "mlp"), ("gru_linear", "mlp"), ("pure_rnn", "mlp"),
                 ("rnn", "gru_linear"), ("gru_linear", "pure_rnn")):
        w = sum(1 for r in rows
                if r["vals"]["tangling"][a] < r["vals"]["tangling"][b])
        med = st.median([r["vals"]["tangling"][b] / r["vals"]["tangling"][a]
                         for r in rows])
        print(f"  {LABEL[a]:14s} less tangled than {LABEL[b]:14s} "
              f"{w}/{n}   median {med:5.2f}x   sign p={sign_p(w, n):.4f}")

    json.dump({"per_mouse": rows, "val_mse": val_mse,
               "systems": SYSTEMS, "labels": LABEL},
              open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
