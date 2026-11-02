"""
tangling_corr.py
================
Does network tangling CO-VARY with M1 tangling? (tangling_compare.py compares
levels; this asks whether they move together.) Three grains, each with a null:

  across mice   Spearman over the 6 mice of reach-averaged median Q.
                n = 6: |rho| >= 0.886 for p < .05 -- descriptive.
  over time     per mouse, Pearson r between the M1 and network Q(t) time
                courses (50 points) of the reach-averaged trajectories; null =
                N_CIRC circular shifts of M1's Q(t). Reported: median r over mice,
                and per mouse whether r beats its circular-shift null.
  per reach     within-mouse Spearman across reaches of per-reach median Q,
                Stouffer Z over mice; the same statistic against SPIKE-SHUFFLED
                M1 (same counts, random times) is the null -- per-reach M1
                tangling only weakly beats its shuffle.

Same tangling definition and normalisation as tangling_compare.py (Russo Q,
eps = 0.1 x variance, top 6 PCs; M1 raw smoothed rates, units >= 1 spike/reach;
other systems range-normalised). Networks: trained, N_SEEDS seeds; per-mouse /
per-reach values are medians over seeds.

Output: tangling_corr.json
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_corr.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, shuffle_counts, fast_resample  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import (K, ALPHA, CLS, CONDS, rangenorm,         # noqa: E402
                              inputs_for)

N_SEEDS, N_CIRC, N_SHUF_REACH = 10, 1000, 5
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"][:N_SEEDS]
OUT = HERE / "tangling_corr.json"
rng = np.random.default_rng(41)


def q_t(A):
    """Russo Q(t) on top-K PCs (same definition as tangling_compare.tangling)."""
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    X = X @ Vt[:K].T
    dX = np.gradient(X, axis=0)
    eps = ALPHA * float(np.sum(X.var(0)))
    ds = np.sum((X[:, None] - X[None]) ** 2, -1)
    dd = np.sum((dX[:, None] - dX[None]) ** 2, -1)
    q = dd / (ds + eps)
    np.fill_diagonal(q, 0.0)
    return q.max(1)


def m1_rates(C, ku):
    return fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku]


def stouffer(x_by, y_by, mice):
    zs = []
    for m in mice:
        x, y = np.asarray(x_by[m]), np.asarray(y_by[m])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6:
            continue
        rho = spearmanr(x[ok], y[ok]).correlation
        if np.isfinite(rho):
            zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(ok.sum() - 3))
    return float(np.sum(zs) / np.sqrt(len(zs))) if zs else np.nan


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    del al, wk
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]])
          for m in mice}
    musc = {m: [resample(bm[m][g][1]) for g in gids[m]] for m in mice}
    kin = {m: [resample(bm[m][g][2]) for g in gids[m]] for m in mice}
    Mo = musc[mice[0]][0].shape[-1]
    del bm

    # ---------------- M1: averaged Q(t), per-reach median Q, and shuffled per-reach
    print("M1 ...", flush=True)
    m1_avgQ, m1_reach, m1_reach_sh = {}, {}, {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        R = [m1_rates(C, ku) for C in Cs]
        m1_avgQ[m] = q_t(np.mean(R, 0))
        m1_reach[m] = [float(np.median(q_t(r))) for r in R]
        m1_reach_sh[m] = [float(np.median([np.median(q_t(m1_rates(shuffle_counts(C), ku)))
                                           for _ in range(N_SHUF_REACH)])) for C in Cs]

    # ---------------- other systems: averaged Q(t) per mouse, per-reach median Q
    systems = {}

    def add(name, per_reach_traj):           # per_reach_traj[m] = list of (T, D) per reach
        avgQ = {m: q_t(rangenorm(np.mean(per_reach_traj[m], 0))) for m in mice}
        reachQ = {m: [float(np.median(q_t(rangenorm(a)))) for a in per_reach_traj[m]]
                  for m in mice}
        return avgQ, reachQ

    systems["muscles"] = add("muscles", musc)
    systems["kinematics"] = add("kinematics", kin)
    for cond, prefix, archs in CONDS:
        for tag in archs:
            per_seed_avg, per_seed_reach = [], []
            for s in SEEDS:
                torch.manual_seed(s)
                U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                             map_location=DEVICE, weights_only=True))
                n.eval()
                tr = {}
                for m in mice:
                    U, off = inputs_for(cond, Xm[m])
                    with torch.no_grad():
                        Ut = torch.from_numpy(U).to(DEVICE)
                        H = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                    tr[m] = [resample(h) for h in H[:, off:]]
                a, r = add(tag, tr)
                per_seed_avg.append(a)
                per_seed_reach.append(r)
            avgQ = {m: np.median([a[m] for a in per_seed_avg], 0) for m in mice}
            reachQ = {m: list(np.median([r[m] for r in per_seed_reach], 0)) for m in mice}
            systems[f"{cond}|{tag}"] = (avgQ, reachQ)
        print(f"   {cond} done", flush=True)

    # ---------------- statistics
    res = {"mice": mice, "rows": {}}
    m1_level = [float(np.median(m1_avgQ[m])) for m in mice]
    print(f"\n{'system':24s}{'across mice rho':>17}{'time-course r':>15}{'beats circ':>12}"
          f"{'per-reach Z':>13}{'vs shuffled M1 Z':>18}")
    for name, (avgQ, reachQ) in systems.items():
        lvl = [float(np.median(avgQ[m])) for m in mice]
        rho = spearmanr(m1_level, lvl)
        rs, beats = [], 0
        for m in mice:
            r = pearsonr(m1_avgQ[m], avgQ[m])[0]
            null = np.array([pearsonr(np.roll(m1_avgQ[m], rng.integers(5, 45)), avgQ[m])[0]
                             for _ in range(N_CIRC)])
            rs.append(r)
            beats += int((1 + np.sum(null >= r)) / (1 + N_CIRC) < .05)
        z = stouffer(m1_reach, reachQ, mice)
        z_sh = stouffer(m1_reach_sh, reachQ, mice)
        res["rows"][name] = dict(rho_mice=float(rho.correlation), p_mice=float(rho.pvalue),
                                 time_r=[float(x) for x in rs], time_r_median=float(np.median(rs)),
                                 time_beats_circ=beats, reach_Z=z, reach_Z_shuffled=z_sh)
        print(f"{name:24s}{rho.correlation:>+11.2f} (p {rho.pvalue:.2f}){np.median(rs):>+11.2f}"
              f"{beats:>9}/{len(mice)}{z:>+13.2f}{z_sh:>+18.2f}")
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
