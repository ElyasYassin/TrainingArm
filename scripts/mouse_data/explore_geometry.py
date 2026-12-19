"""
explore_geometry.py
===================
Whole-trajectory geometry, new sims (13 mice, reviewed reaches, reviewed nets).
For every system (M1, kinematics, muscles, nets x trained/untrained x 10 seeds) and mouse:
reach-averaged trajectory (M1 raw rates; others range-normalised), centred, top-6 PCs,
scaled to unit norm.

  I  Mantel: mouse x mouse Procrustes distance matrix of M1 vs that of each system
     (do mice with similar M1 geometry have similar network geometry?). Spearman over
     the 78 mouse pairs, permutation of mouse labels.
  J  Geometry fingerprint: Procrustes similarity of M1(mouse a) to system(mouse b);
     same-mouse minus other-mouse.

Output: explore_geometry.json, figures_mouse_ephys/new_correlation/9_explore/IJ_geometry.png
Run:    cd scripts/mouse_data && conda run -n myosuite python explore_geometry.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

sys.argv = sys.argv[:1] + ["--reviewed"]
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import torch                                                            # noqa: E402
import matplotlib                                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import new_sims_nets as NN                                              # noqa: E402
from new_sims_metrics import screened, NEW, DROP, BIN, SIG_BINS, m1_counts, fast_resample  # noqa: E402
from arch_rotation_corr import resample                                 # noqa: E402
from tangling_compare import CLS, rangenorm                             # noqa: E402
from arch_common import DEVICE                                          # noqa: E402

K = 6
SEEDS = NN.SEEDS[:10]
rng = np.random.default_rng(31)
OUTD = HERE / "figures_mouse_ephys" / "new_correlation" / "9_explore"


def embed(A):
    X = A - A.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:K].T
    return Z / np.linalg.norm(Z)


def psim(A, B):
    """Procrustes similarity (1 = identical up to rotation/reflection) of two unit-norm (T, K)."""
    R, sc = orthogonal_procrustes(A, B)
    return float(np.sum(s := np.linalg.svd(A.T @ B, compute_uv=False)))


def main():
    keep, _ = screened()
    mice = sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)
    bn = NN.load(NEW, mice)
    sets = {m: sorted(g for g in bn[m] if g in keep) for m in mice}
    E = {}
    for m in mice:
        Cs = m1_counts(m, sets[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        E[("M1", m)] = embed(np.mean([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku]
                                      for C in Cs], 0))
        E[("kinematics", m)] = embed(rangenorm(np.mean([resample(bn[m][g][2]) for g in sets[m]], 0)))
        E[("muscles", m)] = embed(rangenorm(np.mean([resample(bn[m][g][1]) for g in sets[m]], 0)))
    scaler = pickle.load(open(NN.CKDIR / "scaler.pkl", "rb"))
    X, _ = NN.prep(bn, sets, scaler)
    names = ["kinematics", "muscles"]
    for c in NN.CONDS:
        for t in NN.ARCHS:
            for st in ("trained", "untrained"):
                if st == "untrained" and t == "gru_linear":
                    continue
                name = f"{c}|{t}|{st}"
                names.append(name)
                for sd in SEEDS:
                    torch.manual_seed(sd)
                    U0, _ = NN.inputs_for(c, next(iter(X.values()))[:1])
                    net = CLS[t](U0.shape[-1], 21).to(DEVICE)
                    if st == "trained":
                        net.load_state_dict(torch.load(NN.CKDIR / f"{NN.CONDS[c]}_{t}_seed{sd}.pt",
                                                       map_location=DEVICE, weights_only=True))
                    net.eval()
                    for m in mice:
                        H, _ = NN.run_net(net, t, c, X[m])
                        E[(name, sd, m)] = embed(rangenorm(np.mean([resample(h) for h in H], 0)))
                print("  ", name, flush=True)

    n = len(mice)
    iu = np.triu_indices(n, 1)

    def dmat(get):
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = 1 - psim(get(mice[i]), get(mice[j]))
        return D

    Dm1 = dmat(lambda m: E[("M1", m)])

    def mantel(D, nperm=5000):
        obs = spearmanr(Dm1[iu], D[iu])[0]
        null = []
        for _ in range(nperm):
            p = rng.permutation(n)
            null.append(spearmanr(Dm1[np.ix_(p, p)][iu], D[iu])[0])
        return float(obs), float((1 + np.sum(np.array(null) >= obs)) / (1 + nperm))

    def finger(get):
        Mx = np.array([[psim(E[("M1", a)], get(b)) for b in mice] for a in mice])
        d = np.diag(Mx).mean()
        off = (Mx.sum() - np.trace(Mx)) / (n * n - n)
        null = []
        for _ in range(3000):
            p = rng.permutation(n)
            dd = Mx[np.arange(n), p]
            null.append(dd.mean() - (Mx.sum() - dd.sum()) / (n * n - n))
        return float(d), float(off), float((1 + np.sum(np.array(null) >= d - off)) / 3001)

    res = {}
    for name in names:
        if name in ("kinematics", "muscles"):
            gets = [lambda m, name=name: E[(name, m)]]
        else:
            gets = [lambda m, name=name, sd=sd: E[(name, sd, m)] for sd in SEEDS]
        mts = [mantel(dmat(g), 1000) for g in gets]
        fps = [finger(g) for g in gets]
        res[name] = dict(mantel_rho=float(np.mean([a for a, _ in mts])),
                         mantel_p_median=float(np.median([b for _, b in mts])),
                         n_seeds_p05=int(sum(b < .05 for _, b in mts)),
                         same=float(np.mean([a for a, _, _ in fps])), other=float(np.mean([b for _, b, _ in fps])),
                         finger_p_median=float(np.median([c for _, _, c in fps])))
        r = res[name]
        print(f"{name:28s} Mantel rho {r['mantel_rho']:+.2f} (median p {r['mantel_p_median']:.2f}, "
              f"{r['n_seeds_p05']}/{len(gets)} seeds p<.05) | Procrustes same {r['same']:.3f} other {r['other']:.3f} "
              f"(p {r['finger_p_median']:.2f})", flush=True)
    json.dump(res, open(HERE / "explore_geometry.json", "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    cols = {"rnn": "#2b8cbe", "gru_linear": "#4aa3d4", "lstm": "#2ca25f", "pure_rnn": "#8c6bb1", "mlp": "#d95f0e"}
    xs = np.arange(len(names))
    for ax, f, yl in ((axes[0], "mantel_rho", "Mantel ρ: M1 mouse-distance vs system mouse-distance"),
                      (axes[1], "same", "Procrustes similarity M1 vs system (same mouse)")):
        for x, nm in zip(xs, names):
            c = "#555" if "|" not in nm else cols[nm.split("|")[1]]
            filled = "|" not in nm or nm.endswith("|trained")
            ax.bar(x, res[nm][f], color=c if filled else "white", edgecolor=c, lw=1.2)
            if f == "same":
                ax.plot([x - .35, x + .35], [res[nm]["other"]] * 2, color="k", lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([nm if "|" not in nm else f"{nm.split('|')[1]}\n{nm.split('|')[0][2:-4]}ms\n{nm.split('|')[2][:3]}"
                            for nm in names], fontsize=6.3)
        ax.set_ylabel(yl, fontsize=8.5); ax.axhline(0, color="k", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(min(r["other"] for r in res.values()) - .05, 1)
    fig.suptitle("I/J  Whole-trajectory geometry (top-6 PCs, Procrustes): left = do mice relate to each other alike "
                 "in M1 and the system; right = same-mouse similarity (bar) vs other-mouse (line)", fontsize=10.5)
    plt.tight_layout(); fig.savefig(OUTD / "IJ_geometry.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
