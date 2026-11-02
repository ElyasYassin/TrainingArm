"""
perf_vs_m1_sweep.py
===================
Does ANY definition of "good performance" predict M1 similarity?

Test MSE gave nothing (all 12 architecture x metric tests null). This widens the
question deliberately: six performance definitions, four outcomes, three
architectures. Because that is a fishing expedition by construction, the
definitions are fixed BEFORE looking, every cell is reported, and
Benjamini-Hochberg is applied across the whole sweep.

Performance definitions
  test_mse     MSE on the held-out test reaches                (the standard one)
  val_mse      MSE on validation -- biased, it selected the checkpoint
  keep_mse     MSE on the v2-keep reaches of the 8 M1 mice -- the EXACT reaches
               the M1 comparison runs on, which the random split ignores
  all_mse      MSE over all 409 reaches
  gap          test_mse - val_mse: generalisation gap, not raw skill
  pred_corr    mean Pearson r between predicted and true activation per muscle
               -- shape agreement rather than squared error

Outcomes: the three metrics' M1 correlation, plus the composite.

Run: cd scripts/mouse_data && conda run -n myosuite python perf_vs_m1_sweep.py
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import pearsonr

HERE = Path("."); sys.path.insert(0, ".")
from arch_common import (MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN,
                         DEVICE, load_reaches_by_mouse, neural_mice)
from reach_quality import keep_gids

CLS = {"gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN, "mlp": MuscleMLP}
LAB = {"gru_linear": "GRU + linear", "pure_rnn": "vanilla RNN", "mlp": "feedforward"}
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
d = json.load(open("arch_seeds.json")); SEEDS = d["seeds"]; TR = d["results"]
meta = json.load(open("arch_train_v2.json"))
scaler = pickle.load(open("arch_scaler_v2.pkl", "rb"))

by = load_reaches_by_mouse(keep_mice=neural_mice())
look = {g: v for dd in by.values() for g, v in dd.items()}
keep = set(keep_gids())
SETS = {"test": [g for g in meta["split"]["test"] if g in look],
        "val": [g for g in meta["split"]["val"] if g in look],
        "keep": [g for g in look if g in keep],
        "all": list(look)}
print({k: len(v) for k, v in SETS.items()})

CACHE = Path("perf_sweep_perf.json")
if CACHE.exists():
    perf = json.load(open(CACHE))
else:
    perf = {}
    for tag, cls in CLS.items():
        for s in SEEDS:
            p = Path(f"arch_{tag}_seed{s}.pt")
            if not p.exists():
                continue
            m = cls(18, 21).to(DEVICE)
            m.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
            m.eval()
            rec = {}
            with torch.no_grad():
                for name, gids in SETS.items():
                    X = np.stack([scaler.transform(look[g][0]).astype(np.float32) for g in gids])
                    Y = np.stack([look[g][1] for g in gids])
                    P = m(torch.from_numpy(X).to(DEVICE)).cpu().numpy()
                    rec[f"{name}_mse"] = float(np.mean((P - Y) ** 2))
                    if name == "test":
                        Pf, Yf = P.reshape(-1, 21), Y.reshape(-1, 21)
                        rs = [pearsonr(Pf[:, j], Yf[:, j])[0] for j in range(21)
                              if np.std(Yf[:, j]) > 1e-9 and np.std(Pf[:, j]) > 1e-9]
                        rec["pred_corr"] = float(np.mean(rs))
            rec["gap"] = rec["test_mse"] - rec["val_mse"]
            perf[f"{tag}|{s}"] = rec
            print(f"  {tag} seed {s}: test {rec['test_mse']:.5f} keep {rec['keep_mse']:.5f}")
    json.dump(perf, open(CACHE, "w"), indent=1)

draws = pickle.load(open("granularity_full.pkl", "rb"))["per-mouse"]["draws"]
ms = sorted({m for dd in draws for m in dd}, key=int)
avg = {m: {s: {mk: float(np.nanmean([dd[m][s][mk] for dd in draws if m in dd]))
               for mk, _ in METRICS} for s in draws[0][m]} for m in ms}

def r_of(tag, seed, mk):
    k = f"{tag}|{seed}"
    x = np.array([avg[m][k][mk] for m in ms]); y = np.array([avg[m]["m1"][mk] for m in ms])
    g = np.isfinite(x) & np.isfinite(y)
    return pearsonr(x[g], y[g])[0] if g.sum() >= 4 and np.ptp(x[g]) > 0 else np.nan

PERFS = ["test_mse", "val_mse", "keep_mse", "all_mse", "gap", "pred_corr"]
rows = []
for tag in CLS:
    for pf in PERFS:
        pv = np.array([perf[f"{tag}|{s}"][pf] for s in SEEDS])
        outs = {ml: np.array([r_of(tag, s, mk) for s in SEEDS]) for mk, ml in METRICS}
        outs["COMPOSITE"] = np.nanmean(np.vstack(list(outs.values())), axis=0)
        for oname, ov in outs.items():
            g = np.isfinite(pv) & np.isfinite(ov)
            r, p = pearsonr(pv[g], ov[g])
            rows.append((LAB[tag], pf, oname, float(r), float(p), int(g.sum())))

ps = np.array([r[4] for r in rows]); m = ps.size
order = np.argsort(ps); thr = (np.arange(1, m + 1) / m) * 0.05
passed = ps[order] <= thr
bh = np.zeros(m, bool)
if passed.any():
    bh[order[:np.max(np.flatnonzero(passed)) + 1]] = True

print(f"\n{'='*92}\n{m} tests: 3 architectures x {len(PERFS)} performance "
      f"definitions x 4 outcomes\n{'='*92}")
print(f"  {'architecture':16s}{'performance':12s}{'outcome':13s}{'r':>8}{'p':>9}{'BH':>5}")
for i, (a, pf, o, r, p, n) in enumerate(rows):
    if p < 0.05 or bh[i]:
        print(f"  {a:16s}{pf:12s}{o:13s}{r:+8.3f}{p:9.4f}{'  *' if bh[i] else '  .'}")
print(f"\n  nominal p<0.05: {int((ps<0.05).sum())}/{m}   survive BH: {int(bh.sum())}/{m}"
      f"   expected by chance: {0.05*m:.1f}")
json.dump([{"arch": a, "perf": pf, "outcome": o, "r": r, "p": p, "n": n,
            "bh": bool(bh[i])} for i, (a, pf, o, r, p, n) in enumerate(rows)],
          open("perf_vs_m1_sweep.json", "w"), indent=1)
print("\nWrote perf_vs_m1_sweep.json")
