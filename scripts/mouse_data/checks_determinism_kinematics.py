"""
checks_determinism_kinematics.py
================================
Two checks on the publishable result (MLP R2_skew -> M1 R2_skew, mixed p=0.044;
MLP complex-eig ~ M1 across mice, r=0.84).

1. DETERMINISM: threads pinned to 1 (set OMP/MKL/OPENBLAS_NUM_THREADS=1 in env).
   Chunk metrics recomputed FRESH (no cache) so any jPCA/best-8 nondeterminism
   shows. Prints a hash of all chunk values + the key stats. Run twice; identical
   hash => the numbers are locked.

2. KINEMATICS PARTIAL: the MLP is driven by kinematics and M1 relates to kinematics,
   so the correspondence could be mediated. Add kinematic rotationality as a
   covariate:
     chunk : M1 ~ MLP + KIN + (1|mouse)   -> does MLP survive controlling for KIN?
     mouse : partial corr r(MLP, M1 | KIN) for complex-eig.
   Kinematics = the model input trajectories X (what the MLP actually sees).

Run: cd scripts/mouse_data && \
     OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
     conda run -n myosuite python checks_determinism_kinematics.py
"""
from __future__ import annotations
import hashlib
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
import statsmodels.formula.api as smf

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data
from rotation_m1_rebuilt import m1_reach, _zscore

HERE = Path(__file__).parent
CHUNK_K = 10
SYSK = ("m1_new", "rnn", "mlp", "kin")


def build_traj():
    cache = HERE / "traj_with_kin.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    scaler = pickle.load(open(HERE / "arch_scaler.pkl", "rb"))
    models = load_models(in_sz, out_sz)
    traj = {}
    for m in sorted(by_mouse, key=int):
        d = {}
        for gid in sorted(by_mouse[m]):
            M = m1_reach(m, gid)
            if M is None:
                continue
            X = by_mouse[m][gid][0]
            xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            d[gid] = {"rnn": rnn_h, "mlp": mlp_h, "m1_new": _zscore(resample(M)),
                      "kin": resample(np.asarray(X, float))}
        if len(d) >= 3:
            traj[m] = d
    pickle.dump(traj, cache.open("wb"))
    return traj


def mvals(traj_m, gids, sysk):
    r = analyse_data({i: traj_m[g][sysk] for i, g in enumerate(gids)}, TIMES)
    return None if r is None else {"r2_skew": r["r2_skew"], "eigscore": r["eigscore"]}


def main():
    traj = build_traj()
    # ---- fresh chunk + per-mouse compute (NO cache) ----
    chunk_pts, permouse = [], {}
    for m, d in traj.items():
        gids = sorted(d)
        permouse[m] = {s: mvals(d, gids, s) for s in SYSK}
        for c in range(len(gids) // CHUNK_K):
            ch = gids[c*CHUNK_K:(c+1)*CHUNK_K]
            rec = {"mouse": m, "vals": {}}
            good = True
            for s in SYSK:
                v = mvals(d, ch, s)
                if v is None:
                    good = False; break
                rec["vals"][s] = v
            if good:
                chunk_pts.append(rec)

    # ---- determinism hash ----
    flat = []
    for p in chunk_pts:
        for s in SYSK:
            for mk in ("r2_skew", "eigscore"):
                flat.append(f"{p['mouse']}:{s}:{mk}:{p['vals'][s][mk]:.6f}")
    h = hashlib.md5("|".join(flat).encode()).hexdigest()
    print(f"[determinism] {len(chunk_pts)} chunks, hash of all chunk values = {h}")
    print(f"[determinism] run this twice with threads pinned; identical hash = locked\n")

    # ---- Check on R2_skew: chunk mixed models, MLP with/without KIN ----
    def dfk(mk):
        return pd.DataFrame({
            "m1": [p["vals"]["m1_new"][mk] for p in chunk_pts],
            "mlp": [p["vals"]["mlp"][mk] for p in chunk_pts],
            "rnn": [p["vals"]["rnn"][mk] for p in chunk_pts],
            "kin": [p["vals"]["kin"][mk] for p in chunk_pts],
            "mouse": [p["mouse"] for p in chunk_pts]}).replace([np.inf, -np.inf], np.nan).dropna()

    d = dfk("r2_skew")
    m_only = smf.mixedlm("m1 ~ mlp", d, groups=d["mouse"]).fit(method="lbfgs")
    m_ctrl = smf.mixedlm("m1 ~ mlp + kin", d, groups=d["mouse"]).fit(method="lbfgs")
    print("R2_skew chunk mixed model (n={}, {} mice):".format(len(d), d["mouse"].nunique()))
    print(f"   M1 ~ MLP            : MLP p={m_only.pvalues['mlp']:.3f}")
    print(f"   M1 ~ MLP + KIN      : MLP p={m_ctrl.pvalues['mlp']:.3f}   KIN p={m_ctrl.pvalues['kin']:.3f}")
    print(f"   -> MLP {'SURVIVES' if m_ctrl.pvalues['mlp']<0.05 else 'does NOT survive'} controlling for kinematics\n")

    # ---- Check on complex-eig: per-mouse partial correlation ----
    ms = sorted(permouse, key=int)
    def arr(sysk, mk):
        return np.array([permouse[m][sysk][mk] if permouse[m][sysk] else np.nan for m in ms])
    m1e, mlpe, kine = arr("m1_new", "eigscore"), arr("mlp", "eigscore"), arr("kin", "eigscore")
    ok = np.isfinite(m1e) & np.isfinite(mlpe) & np.isfinite(kine)
    m1e, mlpe, kine = m1e[ok], mlpe[ok], kine[ok]
    r_mm = pearsonr(mlpe, m1e)[0]; r_mk = pearsonr(mlpe, kine)[0]; r_m1k = pearsonr(m1e, kine)[0]
    partial = (r_mm - r_mk*r_m1k) / np.sqrt((1-r_mk**2)*(1-r_m1k**2))
    print(f"Complex-eig per-mouse (n={ok.sum()}):")
    print(f"   r(MLP,M1)={r_mm:+.2f}   r(MLP,KIN)={r_mk:+.2f}   r(M1,KIN)={r_m1k:+.2f}")
    print(f"   partial r(MLP,M1 | KIN) = {partial:+.2f}   (was {r_mm:+.2f})")
    print(f"   -> correspondence is {'ROBUST to' if abs(partial)>0.5 else 'largely EXPLAINED by'} kinematics")


if __name__ == "__main__":
    main()
