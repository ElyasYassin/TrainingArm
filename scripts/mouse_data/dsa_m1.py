"""
dsa_m1.py
=========
Dynamical Similarity Analysis (Ostrow et al., 2023) between M1 and networks.

Per system and mouse (reach-averaged trajectory, 50 points):
  1. top-K PCs, scaled to unit total variance
  2. delay embedding (Hankel, D delays), reduced to rank R by SVD
  3. DMD: linear operator A with z(t+1) = A z(t) (least squares, small ridge)
Two systems are compared by
  DSA      angular Procrustes distance  min_{C in O(R)} arccos <A1, C A2 C^T> / (|A1||A2|)
           (C optimised on the orthogonal group, batched restarts, both det signs)
  eig      Wasserstein (optimal matching) distance between eigenvalue sets
The DSA distance is invariant to rotations of the state space, so it compares
the flow (dynamics), not the neurons or the geometry.

References per mouse: M1 of the OTHER mice (ceiling: how similar M1 is to M1),
spike-shuffled M1, kinematics, muscles. Networks: original 20 seeds, all
conditions/architectures, trained and untrained (tangling_seed_cache.pkl).
Stats: Wilcoxon paired by seed (trained vs untrained), Holm. Two embedding
settings (main D=4,R=10; check D=1,R=6, i.e. plain 6-PC DMD).

Output: dsa_m1.json, figures_mouse_ephys/dsa_m1.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python dsa_m1.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from metrics_vs_untrained import holm                                   # noqa: E402

FIG = HERE / "figures_mouse_ephys"
OUT = HERE / "dsa_m1.json"
K = 6
SETTINGS = {"main": (4, 10), "nodelay": (1, 6)}
N_RESTART, N_ITER, LR = 8, 300, 0.05
N_SHUF = 5
CLAB = {"kin": "kin-driven", "fb25only": "delay 25", "fb50only": "delay 50", "cue": "cue only"}
ALAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "mlp": "MLP"}
UNTR = {"gru_linear": "rnn"}
torch.manual_seed(0)


def operator(A, D, R):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    X = X @ Vt[:K].T
    X = X / np.sqrt(np.sum(X.var(0)))
    H = np.concatenate([X[i: len(X) - D + 1 + i] for i in range(D)], 1)
    U, s, Vt = np.linalg.svd(H - H.mean(0), full_matrices=False)
    Z = H @ Vt[:R].T
    Z0, Z1 = Z[:-1], Z[1:]
    lam = 1e-4 * np.trace(Z0.T @ Z0)
    return np.linalg.solve(Z0.T @ Z0 + lam * np.eye(R), Z0.T @ Z1).T


def dsa(A, Bs):
    """angular Procrustes distance between A and each B in Bs (batched)"""
    R = A.shape[0]
    At = torch.tensor(A, dtype=torch.float64)
    Bt = torch.tensor(np.stack(Bs), dtype=torch.float64)                 # (n, R, R)
    n = len(Bs)
    S = (0.1 * torch.randn(n, N_RESTART, R, R, dtype=torch.float64)).requires_grad_()
    refl = torch.ones(N_RESTART, R, dtype=torch.float64)
    refl[N_RESTART // 2:, 0] = -1.0
    Rf = torch.diag_embed(refl)                                          # (r, R, R)
    opt = torch.optim.Adam([S], lr=LR)
    nA = At.norm()
    nB = Bt.flatten(1).norm(dim=1)[:, None]

    def cos():
        C = torch.matrix_exp(S - S.transpose(-1, -2)) @ Rf
        M = C @ Bt[:, None] @ C.transpose(-1, -2)
        return (M * At).sum((-1, -2)) / (nA * nB)
    for _ in range(N_ITER):
        opt.zero_grad()
        loss = -cos().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        c = cos().max(1).values.clamp(-1, 1)
    return np.arccos(c.numpy())


def eigdist(A, B):
    a, b = np.linalg.eigvals(A), np.linalg.eigvals(B)
    Dm = np.abs(a[:, None] - b[None])
    i, j = linear_sum_assignment(Dm)
    return float(Dm[i, j].mean())


def selftest(D, R):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(R, R)) / np.sqrt(R)
    Q, _ = np.linalg.qr(rng.normal(size=(R, R)))
    B = rng.normal(size=(R, R)) / np.sqrt(R)
    d = dsa(A, [Q @ A @ Q.T, B])
    print(f"   self-test (R={R}): rotated copy {d[0]:.3f} rad, random {d[1]:.3f} rad", flush=True)


def main():
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    nets = pickle.load(open(HERE / "tangling_seed_cache.pkl", "rb"))
    mice = c["mice"]
    res = {"mice": mice, "settings": {}}
    for sname, (D, R) in SETTINGS.items():
        print(f"setting {sname}: delays {D}, rank {R}", flush=True)
        selftest(D, R)
        op = lambda A: operator(A, D, R)                                  # noqa: E731
        Am1 = {m: op(c["sys"]["M1"][m]) for m in mice}
        refs = {}
        for m in mice:
            others = [Am1[o] for o in mice if o != m]
            sh = [op(a) for a in c["m1_shuf"][m][:N_SHUF]]
            kin, mus = op(c["sys"]["kinematics"][m]), op(c["sys"]["muscles"][m])
            d = dsa(Am1[m], others + sh + [kin, mus])
            refs[m] = {"M1_other_mice": float(np.mean(d[:len(others)])),
                       "M1_shuffle": float(np.mean(d[len(others):len(others) + len(sh)])),
                       "kinematics": float(d[-2]), "muscles": float(d[-1]),
                       "eig_M1_other_mice": float(np.mean([eigdist(Am1[m], o) for o in others])),
                       "eig_M1_shuffle": float(np.mean([eigdist(Am1[m], o) for o in sh])),
                       "eig_kinematics": eigdist(Am1[m], kin), "eig_muscles": eigdist(Am1[m], mus)}
        out = {"refs": refs, "nets": {}, "eig_M1": {m: np.linalg.eigvals(Am1[m]).tolist() for m in mice}}
        out["eig_M1"] = {m: [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(Am1[m])] for m in mice}
        for i, ((cond, tr, tag, s), dct) in enumerate(nets.items()):
            ops = {m: op(dct[m]) for m in mice}
            dd = [float(dsa(Am1[m], [ops[m]])[0]) for m in mice]
            ee = [eigdist(Am1[m], ops[m]) for m in mice]
            out["nets"].setdefault(f"{cond}|{tr}|{tag}", []).append(
                dict(seed=s, dsa=float(np.mean(dd)), eig=float(np.mean(ee)), dsa_mice=dd,
                     eigvals={m: [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(ops[m])] for m in mice}))
            if i % 100 == 0:
                print(f"   {i}/{len(nets)}", flush=True)
        keys = [k for k in out["nets"] if "|trained|" in k]
        out["tests"] = {k: {} for k in keys}
        for stat in ("dsa", "eig"):
            ps = []
            for k in keys:
                cond, _, tag = k.split("|")
                a = np.array([r[stat] for r in sorted(out["nets"][k], key=lambda r: r["seed"])])
                b = np.array([r[stat] for r in sorted(out["nets"][f"{cond}|untrained|{UNTR.get(tag, tag)}"],
                                                      key=lambda r: r["seed"])])
                ps.append(wilcoxon(a - b).pvalue)
            for k, p in zip(keys, holm(ps)):
                out["tests"][k][stat] = float(p)
        res["settings"][sname] = out
        report(out, mice, sname)
    json.dump(res, OUT.open("w"))
    figure(res["settings"]["main"], mice)


def report(out, mice, sname):
    rf = out["refs"]
    g = lambda k: np.mean([rf[m][k] for m in mice])                      # noqa: E731
    print(f"\n=== DSA distance to M1 (same mouse), setting {sname}; radians, lower = more similar dynamics")
    print(f"   M1 vs other mice (ceiling) {g('M1_other_mice'):.3f}   M1 shuffle {g('M1_shuffle'):.3f}"
          f"   kinematics {g('kinematics'):.3f}   muscles {g('muscles'):.3f}")
    print(f"   eig distance: other mice {g('eig_M1_other_mice'):.3f}  shuffle {g('eig_M1_shuffle'):.3f}"
          f"  kinematics {g('eig_kinematics'):.3f}  muscles {g('eig_muscles'):.3f}")
    print(f"   {'network':28s}{'DSA tr':>9s}{'untr':>8s}{'p_holm':>9s}{'eig tr':>9s}{'untr':>8s}{'p_holm':>9s}")
    for k, rows in out["nets"].items():
        cond, tr, tag = k.split("|")
        if tr != "trained":
            continue
        u = out["nets"][f"{cond}|untrained|{UNTR.get(tag, tag)}"]
        m = lambda rr, s: np.mean([r[s] for r in rr])                     # noqa: E731
        print(f"   {CLAB[cond] + ' ' + ALAB[tag]:28s}{m(rows, 'dsa'):9.3f}{m(u, 'dsa'):8.3f}"
              f"{out['tests'][k]['dsa']:9.1e}{m(rows, 'eig'):9.3f}{m(u, 'eig'):8.3f}{out['tests'][k]['eig']:9.1e}")


def figure(out, mice):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax = axes[0]
    order = [(c, t) for c in CLAB for t in ALAB if f"{c}|trained|{t}" in out["nets"]]
    for i, (c, t) in enumerate(order):
        tr = [r["dsa"] for r in out["nets"][f"{c}|trained|{t}"]]
        un = [r["dsa"] for r in out["nets"][f"{c}|untrained|{UNTR.get(t, t)}"]]
        ax.scatter([i - .15] * len(un), un, s=6, color="0.6")
        ax.scatter([i + .15] * len(tr), tr, s=6, color="C0")
        p = out["tests"][f"{c}|trained|{t}"]["dsa"]
        if p < .05:
            ax.text(i, max(tr + un) + .02, "***" if p < .001 else "**" if p < .01 else "*", ha="center")
    rf = out["refs"]
    for k, col, ls, lab in (("M1_other_mice", "green", "-", "M1 other mice (ceiling)"),
                            ("M1_shuffle", "green", ":", "M1 spike-shuffled"),
                            ("kinematics", "red", "--", "kinematics"), ("muscles", "goldenrod", ":", "muscles")):
        ax.axhline(np.mean([rf[m][k] for m in mice]), color=col, ls=ls, label=lab)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{CLAB[c]}\n{ALAB[t]}" for c, t in order], rotation=90, fontsize=7)
    ax.set_ylabel("DSA distance to M1 (rad)")
    ax.set_title("Dynamical similarity to M1 (lower = more similar); grey untrained, blue trained", fontsize=9.5)
    ax.legend(fontsize=7)
    th = np.linspace(0, 2 * np.pi, 200)
    for ax, (k, lab) in zip(axes[1:], (("M1", "M1"), ("cue|trained|rnn", "cue-only GRU+MLP (trained)"))):
        ax.plot(np.cos(th), np.sin(th), "k-", lw=.6)
        for j, m in enumerate(mice):
            if k == "M1":
                ev = np.array(out["eig_M1"][m])
            else:
                ev = np.concatenate([np.array(r["eigvals"][m]) for r in out["nets"][k]])
            ax.scatter(ev[:, 0], ev[:, 1], s=8 if k == "M1" else 2, alpha=.8 if k == "M1" else .3,
                       color=plt.cm.tab10(j))
        ax.set_aspect("equal"); ax.set_xlim(-.2, 1.2); ax.set_ylim(-.7, .7)
        ax.set_title(f"DMD eigenvalues: {lab}", fontsize=9)
        ax.set_xlabel("real"); ax.set_ylabel("imag")
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"dsa_m1.{ext}", dpi=140, bbox_inches="tight")
    print("\nsaved figures_mouse_ephys/dsa_m1.png/.svg")


if __name__ == "__main__":
    main()
