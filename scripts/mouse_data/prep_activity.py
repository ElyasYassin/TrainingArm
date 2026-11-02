"""
prep_activity.py
================
Preparatory activity: the one part of M1 that predicted anything in the direct
fits (m1_fit_models.py: pre-onset gain) and the part every delay-only network
cannot have (their input is zero before onset). Cue networks DO have a
preparatory period (PREP = 20 steps, ~76 ms of constant start/end-posture input
before the go cue), so two classic signatures can be compared:

  align      Elsayed et al. 2016 alignment index: variance of MOVEMENT activity
             captured by the top-K PCs of PREPARATORY activity, divided by the
             variance captured by movement's own top-K PCs. Low = the two epochs
             use near-orthogonal subspaces. Reported relative to the random-
             subspace baseline (Elsayed's covariance-weighted random subspaces),
             so < 1 = more orthogonal than chance.
  potent     Kaufman et al. 2014 output-null: a ridge map from MOVEMENT activity
             to the muscles defines the top-K_OUT output-potent dimensions; the
             share of preparatory variance falling in them, divided by the share
             of movement variance. < 1 = preparation lives in the output-null
             space.
  prep_mod   preparatory variance / movement variance (how much happens before
             onset at all).

Activity = reach-averaged trajectory per mouse, epoch-wise mean removed, units
soft range-normalised (M1, +5 Hz) or range-normalised (nets). Variance is over
time x reach groups (3 hand-amplitude terciles, as metric_battery.py), so the
epochs have "conditions" as in the original papers.

M1 epochs: prep [onset - PREP_S, onset), move [onset, onset + 1/3 s]; PREP_S =
0.076 s (the networks' prep length) and 0.3 s. Spike-shuffle null (spike times
redrawn within each epoch, 50x). The output map for M1 uses the per-reach
pooled movement activity -> simulated muscles.

Networks: cue-only (rnn, gru_linear, pure_rnn, lstm) and cue + 50 ms feedback
(rnn, gru_linear, pure_rnn), 5 seeds, trained and untrained (same init).

Output: prep_activity.json, figures_mouse_ephys/prep_activity.{png,svg}
        (--seeds 20: all 20 seeds -> prep_activity_20seed.{json,png,svg})
Run:    cd scripts/mouse_data && conda run -n myosuite python prep_activity.py [--seeds 20]
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import RidgeCV
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_cue_train import cue_inputs, PREP, STEP_MS                   # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from m1_alignment_fix import ONSET, MODEL_WIN                          # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, BIN, SIG_BINS         # noqa: E402
from fixed_m1_compare import m1_counts                                 # noqa: E402
from tangling_compare import CLS, rangenorm                            # noqa: E402
from metrics_vs_untrained import UNTR                                  # noqa: E402

SEEDS = [42, 1, 7, 123, 2024]
SUFFIX = ""
if "--seeds" in sys.argv and sys.argv[sys.argv.index("--seeds") + 1] == "20":   # all 20 strict-retrain seeds
    SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
    SUFFIX = "_20seed"
NETS = {"cue": ["rnn", "gru_linear", "pure_rnn", "lstm"], "cue_fb50": ["rnn", "gru_linear", "pure_rnn"]}
LAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "lstm": "LSTM"}
PREP_WINDOWS = (0.076, 0.3)
K, K_OUT, N_RAND, N_SHUF, GROUPS = 4, 4, 500, 50, 3
OUT = HERE / f"prep_activity{SUFFIX}.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(19)


# ------------------------------------------------------------------ measures
def top_pcs(X, k):
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return Vt[:k].T


def var_in(X, W):
    Xc = X - X.mean(0)
    return float(np.sum((Xc @ W) ** 2))


def alignment(P, M):
    """Elsayed alignment index of movement activity in the prep subspace, and its
    ratio to covariance-weighted random subspaces."""
    Wp, Wm = top_pcs(P, K), top_pcs(M, K)
    a = var_in(M, Wp) / var_in(M, Wm)
    Xall = np.concatenate([P - P.mean(0), M - M.mean(0)])
    U, s, _ = np.linalg.svd(np.cov(Xall.T))
    rnd = []
    for _ in range(N_RAND):
        v = U @ np.diag(np.sqrt(s)) @ rng.standard_normal((len(s), K))
        q, _ = np.linalg.qr(v)
        rnd.append(var_in(M, q) / var_in(M, Wm))
    return dict(align=float(a), align_rand=float(np.mean(rnd)), align_rel=float(a / np.mean(rnd)))


def potent(P, M, Wout):
    fp = var_in(P, Wout) / (var_in(P, np.eye(P.shape[1])) + 1e-12)
    fm = var_in(M, Wout) / (var_in(M, np.eye(M.shape[1])) + 1e-12)
    return dict(potent_prep=float(fp), potent_move=float(fm), potent_ratio=float(fp / (fm + 1e-12)))


def out_dims(Xmove, Ymove, n_pc=20):
    """top-K_OUT output-potent directions of a ridge map activity -> muscles, fit inside
    the top n_pc movement PCs (standardising single units let near-silent units dominate
    the potent space, which then held ~no movement variance)."""
    Xc = Xmove - Xmove.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:min(n_pc, Vt.shape[0])].T                            # (N, n_pc)
    Z = Xc @ V
    W = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Z / Z.std(0), Ymove).coef_ / Z.std(0)   # (out, n_pc)
    _, _, Wt = np.linalg.svd(W, full_matrices=False)
    return V @ Wt[:K_OUT].T                                      # back to activity space


def measures(Pg, Mg, Wout, scale):
    """Pg, Mg: (groups, T, N) group-averaged prep / move activity."""
    P = np.concatenate([x - x.mean(0) for x in Pg / scale])
    M = np.concatenate([x - x.mean(0) for x in Mg / scale])
    Wn = Wout * scale[:, None]                                  # map directions into the scaled space
    Wn, _ = np.linalg.qr(Wn)
    out = {**alignment(P, M), **potent(P, M, Wn)}
    out["prep_mod"] = float(np.sum(P.var(0)) / (np.sum(M.var(0)) + 1e-12))
    return out


# ------------------------------------------------------------------ data
def m1_epoch(units, t0, t1, n_pts, shuffle=False):
    edges = np.arange(t0 - 0.1, t1 + 0.1 + BIN, BIN)
    C = np.stack([np.histogram(u, bins=edges)[0] for u in units], 1).astype(float)
    if shuffle:                                   # redraw spike times inside the epoch's bins
        inside = (edges[:-1] >= t0) & (edges[:-1] < t1)
        nb = inside.sum()
        for j in range(C.shape[1]):
            n = int(C[inside, j].sum())
            C[inside, j] = np.bincount(rng.integers(0, nb, n), minlength=nb)
    R = gaussian_filter1d(C / BIN, SIG_BINS, axis=0)
    c = (edges[:-1] + edges[1:]) / 2
    return interp1d(c, R, axis=0)(np.linspace(t0, t1, n_pts))


def main():
    t0 = time.time()
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids = D["mice"], D["gids"]
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    groups, musc = {}, {}
    for m in mice:
        amp = np.array([np.max(np.linalg.norm(bm[m][g][2][:, 12:15] - bm[m][g][2][0, 12:15], axis=1))
                        for g in gids[m]])
        groups[m] = np.array_split(np.argsort(amp), GROUPS)
        musc[m] = np.stack([resample(bm[m][g][1]) for g in gids[m]])           # (n, 50, 21)
    res = {"mice": mice, "M1": {}, "M1_shuffle": {}, "nets": {}}

    # ---- M1
    for ps in PREP_WINDOWS:
        n_prep = max(8, int(round(ps / MODEL_WIN * 50)))
        key = f"prep{int(ps * 1000)}ms"
        res["M1"][key], res["M1_shuffle"][key] = {}, {}
        for m in mice:
            units = [np.asarray(u, float) for u in spikes_by_mouse[str(m)]]
            Cs = m1_counts(m, gids[m])
            ku = np.where(np.mean([c.sum(0) for c in Cs], 0) >= 1.0)[0]
            units = [units[j] for j in ku]

            def epochs(shuffle):
                P = np.stack([m1_epoch(units, ONSET[g] - ps, ONSET[g], n_prep, shuffle) for g in gids[m]])
                M = np.stack([m1_epoch(units, ONSET[g], ONSET[g] + MODEL_WIN, 50, shuffle) for g in gids[m]])
                return P, M
            P, M = epochs(False)
            Wout = out_dims(M.reshape(-1, M.shape[-1]), musc[m].reshape(-1, 21))
            scale = np.ptp(np.concatenate([P.mean(0), M.mean(0)]), 0) + 5.0
            gP = np.stack([P[g].mean(0) for g in groups[m]])
            gM = np.stack([M[g].mean(0) for g in groups[m]])
            res["M1"][key][m] = measures(gP, gM, Wout, scale)
            sh = []
            for _ in range(N_SHUF):
                Ps, Ms = epochs(True)
                sh.append(measures(np.stack([Ps[g].mean(0) for g in groups[m]]),
                                   np.stack([Ms[g].mean(0) for g in groups[m]]), Wout, scale))
            res["M1_shuffle"][key][m] = {k: [s[k] for s in sh] for k in sh[0]}
        print(f"M1 {key} done ({time.time() - t0:.0f}s)", flush=True)

    # ---- networks
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    for cond, archs in NETS.items():
        delay = None if cond == "cue" else 50
        prefix = "arch_cue" if cond == "cue" else "arch_cue_fb50"
        for tag in archs:
            for trained in (True, False):
                t = tag if trained else UNTR.get(tag, tag)
                key = f"{cond}|{tag}|{'trained' if trained else 'untrained'}"
                res["nets"][key] = {}
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0 = cue_inputs(Xm[mice[0]][:1], delay)
                    n = CLS[t](U0.shape[-1], 21).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{t}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    per = {}
                    for m in mice:
                        Ut = torch.from_numpy(cue_inputs(Xm[m], delay)).to(DEVICE)
                        with torch.no_grad():
                            H = n.rnn(Ut)[0].cpu().numpy()
                        P, M = H[:, :PREP], np.stack([resample(h) for h in H[:, PREP:]])
                        Wout = out_dims(M.reshape(-1, M.shape[-1]), musc[m].reshape(-1, 21))
                        scale = np.ptp(np.concatenate([P.mean(0), M.mean(0)]), 0) + 1e-6
                        per[m] = measures(np.stack([P[g].mean(0) for g in groups[m]]),
                                          np.stack([M[g].mean(0) for g in groups[m]]), Wout, scale)
                    res["nets"][key][s] = per
                print(f"   {key} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


KEYS = ["align_rel", "potent_ratio", "prep_mod"]


def report(res):
    mice = res["mice"]
    print("\nM1 (median over mice) vs its spike shuffle; per-mouse outside 95% band (side)")
    for w in res["M1"]:
        for k in KEYS:
            v = [res["M1"][w][m][k] for m in mice]
            out = []
            for m in mice:
                s = np.array(res["M1_shuffle"][w][m][k])
                lo, hi = np.percentile(s, [2.5, 97.5])
                x = res["M1"][w][m][k]
                out.append("<" if x < lo else ">" if x > hi else ".")
            sh = np.median([np.median(res["M1_shuffle"][w][m][k]) for m in mice])
            print(f"   {w:10s} {k:13s} M1 {np.median(v):.3f}  shuffle {sh:.3f}  per mouse {''.join(out)}  "
                  + " ".join(f"{x:.2f}" for x in v))
    print("\nNETWORKS (median over seeds of median over mice)")
    for key, per in res["nets"].items():
        print(f"   {key:30s}" + "".join(
            f"  {k} {np.median([np.median([per[s][m][k] for m in mice]) for s in per]):.3f}" for k in KEYS))


def figure(res):
    mice = res["mice"]
    fig, axes = plt.subplots(1, len(KEYS), figsize=(15, 4.8))
    for ax, k in zip(axes, KEYS):
        labels, vals, cols = [], [], []
        for w in res["M1"]:
            labels += [f"M1 {w}", f"M1 shuffle {w}"]
            vals += [[res["M1"][w][m][k] for m in mice],
                     [np.median(res["M1_shuffle"][w][m][k]) for m in mice]]
            cols += ["k", "#aaa"]
        for key, per in res["nets"].items():
            labels.append(key.replace("gru_linear", "GRU+lin").replace("|", " "))
            vals.append([np.median([per[s][m][k] for m in mice]) for s in per])
            cols.append("#2b8cbe" if "untrained" not in key else "#bcd8ea")
        for i, (v, c) in enumerate(zip(vals, cols)):
            ax.scatter(v, [i] * len(v), color=c, s=12)
            ax.plot([np.median(v)] * 2, [i - .35, i + .35], color="k" if c != "#aaa" else "#888", lw=1.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if k == KEYS[0] else [], fontsize=7)
        ax.invert_yaxis()
        if k != "prep_mod":
            ax.axvline(1, color="r", ls="--", lw=1)
        ax.set_xlabel(k)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Preparatory activity: prep/move alignment (Elsayed) and output-null preparation (Kaufman)",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"prep_activity{SUFFIX}.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
