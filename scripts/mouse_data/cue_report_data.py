"""
cue_report_data.py
==================
Every M1 comparison in ROTATION_REPORT.pdf, redone for the CUE-ONLY networks
(arch_cue_train.py) -- and each one run twice: against real M1 and against
spike-time-shuffled M1 (m1_spike_noise_control.py). A comparison only says
something about M1 if real and shuffled M1 give different answers.

  level        per-reach medians, ratio / overlap / TOST (+/-20%) of each cue
               architecture against real M1 and against shuffled M1
  covariation  within-mouse per-reach Spearman, Stouffer Z over mice, for every
               cue seed: vs real M1, vs shuffled M1, vs the kinematics
  shape        reach-averaged trajectories (fixed M1: averaged raw rates,
               units >= 1 spike/reach, z-scored), Procrustes similarity in the
               top-2 PCs, own mouse vs other mice (mouse swap); and the same
               similarity for N_SHUF_AVG shuffled-M1 averages

Also writes best_seed_points_cue.pkl in best_seed_null.py's cache format, so
`best_seed_null.py --set cue` runs the selection-corrected best-seed test on the
cue networks.

Outputs:
    cue_report_data.json
    best_seed_points_cue.pkl

Run:  cd scripts/mouse_data && conda run -n myosuite python cue_report_data.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import METRICS, reach_metrics                   # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from arch_common import (MuscleRNN, MuscleGRULinear, MusclePureRNN,     # noqa: E402
                         DEVICE, load_reaches_by_mouse, neural_mice)
from arch_cue_train import cue_inputs, PREP                            # noqa: E402
from metric_equivalence import overlap_coefficient, tost_log_ratio, SCALE_FREE  # noqa: E402
from m1_spike_noise_control import build as build_m1_variants          # noqa: E402
from fixed_m1_compare import (zs, m1_counts, m1_fixed, shuffle_counts)  # noqa: E402
from trajectory_similarity import shape_similarity                     # noqa: E402

CUE = json.load(open(HERE / "arch_cue_seeds.json"))
CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN}
ARCHS = [t for t in ("rnn", "gru_linear", "pure_rnn") if t in CUE]
MARGIN, N_SHUF_AVG, K_SHAPE = 0.20, 20, 2
OUT = HERE / "cue_report_data.json"
CACHE = HERE / "best_seed_points_cue.pkl"
rng = np.random.default_rng(3)


def top_pcs(A, k=K_SHAPE):
    Z = zs(A)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:k].T


def within_Z(x_by, y_by, mice):
    zs_ = []
    for m in mice:
        x, y = np.asarray(x_by[m], float), np.asarray(y_by[m], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6:
            continue
        rho = spearmanr(x[ok], y[ok]).correlation
        if np.isfinite(rho):
            zs_.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(ok.sum() - 3))
    return float(np.sum(zs_) / np.sqrt(len(zs_))) if zs_ else np.nan


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    F = next(iter(bm[mice[0]].values()))[0].shape[1]
    Mo = next(iter(bm[mice[0]].values()))[1].shape[1]
    seeds = {t: sorted(CUE[t], key=lambda s: list(CUE[t]).index(s)) for t in ARCHS}
    print(f"{len(mice)} mice, {sum(map(len, gids.values()))} reaches; cue seeds: "
          + ", ".join(f"{t} {len(seeds[t])}" for t in ARCHS))

    # ---------------------------------------------------- cue network states
    pts, avg = {}, {}
    for t in ARCHS:
        for s in seeds[t]:
            n = CLS[t](2 * F + 1, Mo).to(DEVICE)
            n.load_state_dict(torch.load(HERE / f"arch_cue_{t}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            n.eval()
            for m in mice:
                X = np.stack([scaler.transform(bm[m][g][0]).astype(np.float32)
                              for g in gids[m]])
                with torch.no_grad():
                    H, _ = n.rnn(torch.from_numpy(cue_inputs(X)).to(DEVICE))
                H = [resample(h) for h in H.cpu().numpy()[:, PREP:]]
                vals = [reach_metrics(h) for h in H]
                pts[(m, t, int(s))] = {mk: np.array([v[mk] for v in vals], float)
                                       for mk, _ in METRICS}
                avg[(m, t, int(s))] = np.mean(H, 0)
        print(f"   cue {t}: {len(seeds[t])} seeds done")
    pickle.dump(pts, CACHE.open("wb"))

    # ---------------------------------------------------- M1 real / shuffled
    print("M1 per-reach variants (real, shuffled) ...")
    V = build_m1_variants(mice, gids)
    m1 = {v: V[v] for v in ("real", "shuffled")}
    kin = {m: ref[m]["kin"] for m in mice}

    res = {"mice": mice, "seeds": {t: [int(s) for s in seeds[t]] for t in ARCHS},
           "level": {}, "cov": {}, "shape": {}}

    # ---------------------------------------------------- level
    for mk, _ in METRICS:
        for t in ARCHS:
            b = np.concatenate([pts[(m, t, int(s))][mk] for m in mice for s in seeds[t]])
            b = b[np.isfinite(b)]
            for v in ("real", "shuffled"):
                a = np.concatenate([m1[v][m][mk] for m in mice])
                a = a[np.isfinite(a)]
                ratio, ci, p = tost_log_ratio(a, b, MARGIN, rng)
                res["level"][f"{mk}|{t}|{v}"] = dict(
                    m1_median=float(np.median(a)), model_median=float(np.median(b)),
                    ratio=ratio, overlap=overlap_coefficient(a, b), tost_p=p,
                    equivalent=bool(p < .05 and mk in SCALE_FREE))

    # ---------------------------------------------------- covariation
    for mk, _ in METRICS:
        for t in ARCHS:
            for refk, refd in [("m1", m1["real"]), ("m1_shuffled", m1["shuffled"]),
                               ("kin", kin)]:
                z = [within_Z({m: refd[m][mk] for m in mice},
                              {m: pts[(m, t, int(s))][mk] for m in mice}, mice)
                     for s in seeds[t]]
                z = np.array(z)
                res["cov"][f"{refk}|{mk}|{t}"] = dict(
                    Z=z.tolist(), median_Z=float(np.nanmedian(z)),
                    n_sig=int(np.sum(np.abs(z) > 1.96)), n_pos=int(np.sum(z > 0)))

    # ---------------------------------------------------- shape, mouse swap
    print("averaged-trajectory shape similarity ...")
    m1avg, m1sh = {}, {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        spr = np.mean([C.sum(0) for C in Cs], 0)
        ku = np.where(spr >= 1.0)[0]
        m1avg[m] = top_pcs(m1_fixed(Cs, ku))
        m1sh[m] = [top_pcs(m1_fixed([shuffle_counts(C) for C in Cs], ku))
                   for _ in range(N_SHUF_AVG)]
    for t in ARCHS:
        own, other, own_sh = [], [], []
        for m in mice:
            for s in seeds[t]:
                B = top_pcs(avg[(m, t, int(s))])
                own.append(shape_similarity(m1avg[m], B)[0])
                own_sh.extend(shape_similarity(S, B)[0] for S in m1sh[m])
                for m2 in mice:
                    if m2 != m:
                        other.append(shape_similarity(m1avg[m],
                                                      top_pcs(avg[(m2, t, int(s))]))[0])
        res["shape"][t] = dict(own=float(np.median(own)), other=float(np.median(other)),
                               shuffled_m1=float(np.median(own_sh)),
                               frac_own_gt_other=float(np.mean(
                                   np.array(own)[:, None] > np.array(other)[None, :])))
    json.dump(res, OUT.open("w"), indent=1)
    print(f"wrote {OUT.name}, {CACHE.name}")

    # --------------------------------------------------- console summary
    for mk, ml in METRICS:
        for t in ARCHS:
            r, sh = res["level"][f"{mk}|{t}|real"], res["level"][f"{mk}|{t}|shuffled"]
            c = {k: res["cov"][f"{k}|{mk}|{t}"] for k in ("m1", "m1_shuffled", "kin")}
            print(f"  {ml:13s}{t:11s} ratio real {r['ratio']:.2f} shuf {sh['ratio']:.2f}"
                  f" | Z m1 {c['m1']['median_Z']:+.2f}[{c['m1']['n_sig']}]"
                  f" shuf {c['m1_shuffled']['median_Z']:+.2f}[{c['m1_shuffled']['n_sig']}]"
                  f" kin {c['kin']['median_Z']:+.2f}[{c['kin']['n_sig']}]")
    for t in ARCHS:
        print(f"  shape {t}: own {res['shape'][t]['own']:.3f} other "
              f"{res['shape'][t]['other']:.3f} shuffled-M1 {res['shape'][t]['shuffled_m1']:.3f}")


if __name__ == "__main__":
    main()
