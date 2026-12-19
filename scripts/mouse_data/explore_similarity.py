"""
explore_similarity.py
=====================
New ways to look for M1 <-> network similarity on the new sims (13 mice, reviewed
reaches, nets retrained on reviewed reaches). One pass over every network; for each
system (M1, kinematics, muscles, every net x trained/untrained x seed) and mouse:

  A  matched tangling: tangling of the average of K random reaches (same reach draws
     for every system), B draws; median over draws. Removes the reach-count confound
     by design. Variant "units": M1 also restricted to U_MIN random units per draw.
     Also the within-mouse covariation across draws (does a draw that makes M1 more
     tangled make the net more tangled?).
  B  Q(t): per-time-point tangling of the all-reach average (shape over the reach).
  C  neural speed profile ||dX/dt|| of the all-reach average, and the condition-
     invariant fraction (variance of the reach-mean / total per-reach variance).
  D  participation ratio of the all-reach average (dimensionality).

Output: explore_similarity.pkl (all raw values; analysis in explore_similarity_report.py)
Run:    cd scripts/mouse_data && conda run -n myosuite python explore_similarity.py
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.argv = sys.argv[:1] + ["--reviewed"]
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import torch                                                            # noqa: E402
import new_sims_nets as NN                                              # noqa: E402
from new_sims_metrics import screened, NEW, DROP, BIN, SIG_BINS, m1_counts, fast_resample  # noqa: E402
from arch_rotation_corr import resample                                 # noqa: E402
from tangling_compare import CLS, rangenorm                             # noqa: E402
from arch_common import DEVICE                                          # noqa: E402

K_REACH = 15
B = 60
OUT = HERE / "explore_similarity.pkl"
rng = np.random.default_rng(2026)


def tang_full(A, k=6, alpha=0.1):
    """Russo Q(t) over time (vector) for trajectory A (T, N)."""
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    X = X @ Vt[:k].T
    dX = np.gradient(X, axis=0)
    eps = alpha * float(np.sum(X.var(0)))
    q = np.sum((dX[:, None] - dX[None]) ** 2, -1) / (np.sum((X[:, None] - X[None]) ** 2, -1) + eps)
    np.fill_diagonal(q, 0.0)
    return q.max(1)


def speed(A):
    return np.linalg.norm(np.gradient(A, axis=0), axis=1)


def pr(A):
    ev = np.linalg.svd(A - A.mean(0), compute_uv=False) ** 2
    return float(ev.sum() ** 2 / np.sum(ev ** 2))


def cis_fraction(P):
    """P: (n, T, N) per-reach normalised trajectories. Share of variance (about the grand
    mean) carried by the time-varying reach-mean."""
    g = P.mean((0, 1))
    tot = np.sum((P - g) ** 2)
    mean_t = P.mean(0)
    return float(P.shape[0] * np.sum((mean_t - g) ** 2) / tot)


def stats(P, is_m1, draws, unit_draws=None):
    """P: (n, T, N) per-reach trajectories (M1: raw rates; others: raw hidden/signal).
    Returns dict of all statistics for one system x mouse."""
    nm = (lambda A: A) if is_m1 else rangenorm
    avg = P.mean(0)
    A = nm(avg)
    Q = tang_full(A)
    out = dict(Q=Q, tang=float(np.median(Q)), speed=speed(A), pr=pr(A))
    # per-reach normalised for CIS: soft-normalise each channel by its range over all reaches
    r = P.max((0, 1)) - P.min((0, 1))
    keep = r > 0
    Pn = P[:, :, keep] / (r[keep] + (5.0 if is_m1 else 0.0))
    out["cis"] = cis_fraction(Pn)
    if draws is not None:
        out["tang_draws"] = np.array([float(np.median(tang_full(nm(P[d].mean(0))))) for d in draws])
        if unit_draws is not None:
            out["tang_draws_units"] = np.array([float(np.median(tang_full(P[d][:, :, u].mean(0))))
                                                for d, u in zip(draws, unit_draws)])
    return out


def main():
    t0 = time.time()
    keep, _ = screened()
    mice = sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)
    bn = NN.load(NEW, mice)
    sets = {m: sorted(g for g in bn[m] if g in keep) for m in mice}
    n = {m: len(sets[m]) for m in mice}
    # M1 per reach
    m1, nunits = {}, {}
    for m in mice:
        Cs = m1_counts(m, sets[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        m1[m] = np.stack([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku] for C in Cs])
        nunits[m] = len(ku)
    u_min = min(nunits.values())
    draws = {m: [rng.choice(n[m], K_REACH, replace=False) for _ in range(B)] if n[m] >= K_REACH else None
             for m in mice}
    udraws = {m: [rng.choice(nunits[m], u_min, replace=False) for _ in range(B)] for m in mice}
    print(f"mice {mice}\nreaches {n}\nunits {nunits} (u_min {u_min})", flush=True)

    res = {"mice": mice, "n_reach": n, "n_units": nunits, "u_min": u_min, "K": K_REACH, "B": B, "sys": {}}
    for m in mice:
        res["sys"][f"M1|{m}"] = stats(m1[m], True, draws[m], udraws[m] if draws[m] is not None else None)
        res["sys"][f"kinematics|{m}"] = stats(np.stack([resample(bn[m][g][2]) for g in sets[m]]), False, draws[m])
        res["sys"][f"muscles|{m}"] = stats(np.stack([resample(bn[m][g][1]) for g in sets[m]]), False, draws[m])
    print(f"data systems done ({time.time() - t0:.0f}s)", flush=True)

    scaler = pickle.load(open(NN.CKDIR / "scaler.pkl", "rb"))
    X, _ = NN.prep(bn, sets, scaler)
    for c in NN.CONDS:
        prefix = NN.CONDS[c]
        for t in NN.ARCHS:
            for st in ("trained", "untrained"):
                if st == "untrained" and t == "gru_linear":
                    continue
                for sd in NN.SEEDS:
                    torch.manual_seed(sd)
                    U0, _ = NN.inputs_for(c, next(iter(X.values()))[:1])
                    net = CLS[t](U0.shape[-1], 21).to(DEVICE)
                    if st == "trained":
                        net.load_state_dict(torch.load(NN.CKDIR / f"{prefix}_{t}_seed{sd}.pt",
                                                       map_location=DEVICE, weights_only=True))
                    net.eval()
                    for m in mice:
                        H, _ = NN.run_net(net, t, c, X[m])
                        P = np.stack([resample(h) for h in H])
                        res["sys"][f"{c}|{t}|{st}|{sd}|{m}"] = stats(P, False, draws[m])
                print(f"   {c} {t} {st} ({time.time() - t0:.0f}s)", flush=True)
                pickle.dump(res, open(OUT, "wb"))
    pickle.dump(res, open(OUT, "wb"))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
