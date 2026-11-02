"""
rnn_intrinsic.py
================
Is the GRU's recurrence doing INTRINSIC dynamical work on the kinematics->muscle
task, or is its hidden state just a (memoryless) tracker of the kinematic input?

Decomposition. The MLP is a memoryless, per-timestep function of the same input,
so its hidden state is "everything a memoryless net extracts from the input."
We linearly predict the RNN hidden state from the MLP hidden state (pooled over
all timepoints) and split:

    RNN_hidden  =  input_driven  +  intrinsic_residual
    input_driven      = ridge(RNN_hidden ~ MLP_hidden)   # memoryless-explainable
    intrinsic_residual = RNN_hidden - input_driven        # needs recurrence/history

Then we ask, per mouse (reaches = jPCA conditions, reach-windowed M1):
  1. How much RNN-hidden variance is memoryless-explainable (R² vs MLP, and vs the
     raw instantaneous input x_t)?  Low R² => lots of intrinsic state.
  2. Where do the ROTATIONS live — full RNN vs input_driven vs intrinsic_residual
     (circulation + R²_skew)?
  3. Does the intrinsic_residual resemble M1 better than input_driven (SVCCA vs a
     condition-shuffle null)?

Run in the myosuite env (after arch_train.py):
    cd scripts/mouse_data && python rnn_intrinsic.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data, OUT
from rotation_m1_rebuilt import m1_reach, _zscore
from arch_cca import svcca_with_null

HERE = Path(__file__).parent
T = 50
ALPHAS = [0.1, 1.0, 10.0, 100.0]


def varfrac(part, whole):
    return float(np.sum(np.var(part, axis=0)) / (np.sum(np.var(whole, axis=0)) + 1e-12))


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    # ── per-reach trajectories: scaled input, RNN hidden, MLP hidden, M1 ──────
    traj = {}   # mouse -> list of dict(x, rnn, mlp, m1)
    for m in sorted(by_mouse, key=int):
        seq = []
        for gid in sorted(by_mouse[m]):
            M = m1_reach(m, gid)
            if M is None:
                continue
            Xraw = by_mouse[m][gid][0]
            xs = scaler.transform(Xraw).astype(np.float32)
            xt = torch.from_numpy(xs).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            seq.append({"x": resample(xs), "rnn": rnn_h, "mlp": mlp_h,
                        "m1": _zscore(resample(M))})
        if len(seq) >= 3:
            traj[m] = seq
    print(f"Mice: {sorted(traj, key=int)}   "
          f"reaches: { {m: len(traj[m]) for m in sorted(traj, key=int)} }\n")

    # ── pooled decomposition: RNN_hidden ~ MLP_hidden  and  ~ instantaneous x ─
    RNN = np.vstack([d["rnn"] for m in traj for d in traj[m]])
    MLP = np.vstack([d["mlp"] for m in traj for d in traj[m]])
    Xin = np.vstack([d["x"]   for m in traj for d in traj[m]])

    reg_mlp = RidgeCV(alphas=ALPHAS).fit(MLP, RNN)
    r2_mlp = r2_score(RNN, reg_mlp.predict(MLP), multioutput="variance_weighted")
    reg_x = RidgeCV(alphas=ALPHAS).fit(Xin, RNN)
    r2_x = r2_score(RNN, reg_x.predict(Xin), multioutput="variance_weighted")
    # how memoryless is the MLP itself (sanity): MLP ~ instantaneous x
    reg_mx = RidgeCV(alphas=ALPHAS).fit(Xin, MLP)
    r2_mx = r2_score(MLP, reg_mx.predict(Xin), multioutput="variance_weighted")

    print("="*68)
    print("DECOMPOSITION (pooled timepoints, variance-weighted R²)")
    print("="*68)
    print(f"  RNN hidden  ~ MLP hidden (memoryless rep) : R² = {r2_mlp:.3f}  "
          f"=> intrinsic fraction ≈ {1-r2_mlp:.3f}")
    print(f"  RNN hidden  ~ instantaneous input x_t     : R² = {r2_x:.3f}")
    print(f"  MLP hidden  ~ instantaneous input x_t     : R² = {r2_mx:.3f}  (MLP linearity sanity)")

    # ── per-reach split using the MLP-based predictor ────────────────────────
    W, b = reg_mlp.coef_, reg_mlp.intercept_
    for m in traj:
        for d in traj[m]:
            d["id"] = d["mlp"] @ W.T + b          # input_driven (memoryless-explainable)
            d["res"] = d["rnn"] - d["id"]         # intrinsic residual

    vf_id = np.mean([varfrac(d["id"], d["rnn"]) for m in traj for d in traj[m]])
    vf_res = np.mean([varfrac(d["res"], d["rnn"]) for m in traj for d in traj[m]])
    print(f"\n  variance fraction of RNN hidden:  input_driven≈{vf_id:.2f}  "
          f"intrinsic_residual≈{vf_res:.2f}")

    # ── 2. where do the rotations live? (per mouse, reaches as conditions) ────
    print("\n" + "="*68)
    print("ROTATION of full RNN vs input_driven vs intrinsic_residual")
    print("="*68)
    print(f"  {'mouse':<6} | {'circulation':^26} | {'R²_skew':^26}")
    print(f"  {'':<6} | {'full':>8}{'in_drv':>9}{'resid':>9} | {'full':>8}{'in_drv':>9}{'resid':>9}")
    agg = {k: {"circ": [], "r2_skew": []} for k in ("rnn", "id", "res")}
    for m in sorted(traj, key=int):
        seq = traj[m]
        row = {}
        for k in ("rnn", "id", "res"):
            met = analyse_data({i: d[k] for i, d in enumerate(seq)}, TIMES)
            row[k] = met
            if met:
                agg[k]["circ"].append(met["circ"]); agg[k]["r2_skew"].append(met["r2_skew"])
        if all(row[k] for k in row):
            print(f"  M{m:<5} | {row['rnn']['circ']:>8.3f}{row['id']['circ']:>9.3f}"
                  f"{row['res']['circ']:>9.3f} | {row['rnn']['r2_skew']:>8.3f}"
                  f"{row['id']['r2_skew']:>9.3f}{row['res']['r2_skew']:>9.3f}")
    print(f"  {'mean':<6} | "
          f"{np.mean(agg['rnn']['circ']):>8.3f}{np.mean(agg['id']['circ']):>9.3f}"
          f"{np.mean(agg['res']['circ']):>9.3f} | "
          f"{np.mean(agg['rnn']['r2_skew']):>8.3f}{np.mean(agg['id']['r2_skew']):>9.3f}"
          f"{np.mean(agg['res']['r2_skew']):>9.3f}")

    # ── 3. which part resembles M1? SVCCA vs condition-shuffle null ───────────
    print("\n" + "="*68)
    print("SVCCA vs reach-windowed M1  (obs − null;  >0 ⇒ above chance)")
    print("="*68)
    print(f"  {'mouse':<6} {'full_RNN':>16} {'input_driven':>16} {'intrinsic_res':>16}")
    sums = {k: [] for k in ("rnn", "id", "res")}
    for m in sorted(traj, key=int):
        seq = traj[m]
        nrch = len(seq)
        m1 = np.vstack([d["m1"] for d in seq])
        out = {}
        for k in ("rnn", "id", "res"):
            rep = np.vstack([d[k] for d in seq])
            r = svcca_with_null(rep, m1, nrch, T, n_perm=200)
            out[k] = r; sums[k].append(r["obs"] - r["null_mean"])
        print(f"  M{m:<5} "
              f"{out['rnn']['obs']-out['rnn']['null_mean']:>+8.3f}(p{out['rnn']['p']:.2f})"
              f"{out['id']['obs']-out['id']['null_mean']:>+8.3f}(p{out['id']['p']:.2f})"
              f"{out['res']['obs']-out['res']['null_mean']:>+8.3f}(p{out['res']['p']:.2f})")
    print(f"  {'mean':<6} "
          f"{np.mean(sums['rnn']):>+8.3f}{'':>7}{np.mean(sums['id']):>+8.3f}{'':>7}"
          f"{np.mean(sums['res']):>+8.3f}")


if __name__ == "__main__":
    main()
