"""
tangling_compare.py
===================
Trajectory tangling (Russo et al. 2018) of M1, muscles, kinematics and every
network condition, on reach-averaged trajectories -- the one M1 measure that
beats the spike-shuffle control (m1_minimal_preproc.py: raw-smoothed averaged
M1 is less tangled than its shuffle in 5/6 mice).

    Q(t) = max_t' ||dx(t) - dx(t')||^2 / (||x(t) - x(t')||^2 + eps)
    eps  = ALPHA * total variance of x  -> invariant to the amplitude of x
x = top-K PCs of the reach-averaged trajectory, all systems on the same 50-point
grid over the same physical window (reach onset + 1/3 s), so the time scale is
common. Summaries over t: median and 90th percentile of Q(t).

Per-dimension normalisation before PCA (nothing else):
    M1 raw        none (raw smoothed rates; the version that passed the shuffle),
                  units with >= 1 spike/reach on average
    M1 softnorm   rate / (range + 5 Hz)  (Russo et al.)
    everything    rate-free signals (muscle activations, kinematics in mixed
    else          units, network hidden units): x / range
M1 also gets N_SHUF spike-time shuffles (same count per neuron per reach) through
the identical pipeline.

Systems (6 mice, the 203 v2 reaches, averaged per mouse):
    M1 raw, M1 softnorm, muscles (OpenSim activations), kinematics, and networks
    trained + untrained: kin-driven (0 ms), delay-only 25 / 50 ms, cue-only.
    N_SEEDS seeds each; network value = median over seeds per mouse.

Output: tangling_compare.json, figures_mouse_ephys/tangling_compare.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_compare.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import (MuscleRNN, MuscleGRULinear, MusclePureRNN,     # noqa: E402
                         MuscleMLP, MuscleLSTM, DEVICE, load_reaches_by_mouse, neural_mice)
from arch_cue_train import cue_inputs, delayed_only_inputs, PREP       # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, shuffle_counts, fast_resample  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

K, ALPHA, N_SHUF, N_SEEDS = 6, 0.1, 200, 10
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"][:N_SEEDS]
CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN,
       "mlp": MuscleMLP, "lstm": MuscleLSTM}
# delay-only conditions carry the LSTM too (trained for them by retrain_strict.sh
# and run_delay_sweep.sh); 100 / 150 ms added 2026-10-15 for the delay sweep
_FB = ["rnn", "gru_linear", "pure_rnn", "mlp", "lstm"]
CONDS = [("kin", "arch", ["rnn", "gru_linear", "pure_rnn", "mlp"]),
         ("fb25only", "arch_fb25only", _FB),
         ("fb50only", "arch_fb50only", _FB),
         ("fb100only", "arch_fb100only", _FB),
         ("fb150only", "arch_fb150only", _FB),
         ("cue", "arch_cue", ["rnn", "gru_linear", "pure_rnn"])]
CLAB = {"kin": "kin-driven (0 ms)", "fb25only": "delay 25 ms", "fb50only": "delay 50 ms",
        "fb100only": "delay 100 ms", "fb150only": "delay 150 ms", "cue": "cue only"}
OUT = HERE / "tangling_compare.json"
rng = np.random.default_rng(31)


def tangling(A):
    """Median and 90th percentile over t of Russo tangling, top-K PCs."""
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    X = X @ Vt[:K].T
    dX = np.gradient(X, axis=0)
    eps = ALPHA * float(np.sum(X.var(0)))
    ds = np.sum((X[:, None] - X[None]) ** 2, -1)
    dd = np.sum((dX[:, None] - dX[None]) ** 2, -1)
    q = dd / (ds + eps)
    np.fill_diagonal(q, 0.0)
    Q = q.max(1)
    return float(np.median(Q)), float(np.percentile(Q, 90))


def rangenorm(A, c=0.0):
    A = np.asarray(A, float)
    r = A.max(0) - A.min(0)
    keep = r > 0
    return A[:, keep] / (r[keep] + c)


def m1_avg(Cs, ku, soft):
    R = np.mean([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0)) for C in Cs], 0)
    R = R[:, ku]
    return rangenorm(R, 5.0) if soft else R


def inputs_for(cond, X):
    if cond == "kin":
        return X, 0
    if cond.endswith("only"):
        return delayed_only_inputs(X, int(cond[2:-4])), PREP
    return cue_inputs(X), PREP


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
    musc = {m: np.mean([resample(bm[m][g][1]) for g in gids[m]], 0) for m in mice}
    kinav = {m: np.mean([resample(bm[m][g][2]) for g in gids[m]], 0) for m in mice}
    F, Mo = Xm[mice[0]].shape[-1], musc[mice[0]].shape[-1]
    del bm

    res = {"mice": mice, "k": K, "alpha": ALPHA, "rows": {}}

    def put(key, per_mouse):
        res["rows"][key] = {"per_mouse": per_mouse,
                            "median": float(np.median([v[0] for v in per_mouse.values()])),
                            "p90": float(np.median([v[1] for v in per_mouse.values()]))}

    print("M1 + shuffles ...", flush=True)
    for soft in (False, True):
        key = "M1 softnorm" if soft else "M1 raw"
        real, null = {}, {}
        for m in mice:
            Cs = m1_counts(m, gids[m])
            ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
            real[m] = tangling(m1_avg(Cs, ku, soft))
            null[m] = [tangling(m1_avg([shuffle_counts(C) for C in Cs], ku, soft))
                       for _ in range(N_SHUF)]
        put(key, real)
        res["rows"][key]["shuffle"] = {
            m: dict(median=float(np.median([x[0] for x in null[m]])),
                    p_median=float((1 + sum(x[0] <= real[m][0] for x in null[m])) / (1 + N_SHUF)),
                    p_p90=float((1 + sum(x[1] <= real[m][1] for x in null[m])) / (1 + N_SHUF)))
            for m in mice}
    put("muscles", {m: tangling(rangenorm(musc[m])) for m in mice})
    put("kinematics", {m: tangling(rangenorm(kinav[m])) for m in mice})

    for cond, prefix, archs in CONDS:
        for trained in (True, False):
            for tag in archs:
                if not trained and tag == "gru_linear":
                    continue
                vals = {m: [] for m in mice}
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, off = inputs_for(cond, Xm[mice[0]][:1])
                    n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            H = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        avg = np.mean([resample(h) for h in H[:, off:]], 0)
                        vals[m].append(tangling(rangenorm(avg)))
                put(f"{cond}|{'trained' if trained else 'untrained'}|{tag}",
                    {m: (float(np.median([v[0] for v in vals[m]])),
                         float(np.median([v[1] for v in vals[m]]))) for m in mice})
        print(f"   {cond} done", flush=True)

    report(res, mice)
    json.dump(res, OUT.open("w"), indent=1)
    figure(res, mice)


def report(res, mice):
    R = res["rows"]
    print(f"\n{'=' * 92}\nTANGLING of reach-averaged trajectories (median of Q(t); "
          f"median over {len(mice)} mice)\n{'=' * 92}")
    for key in ("M1 raw", "M1 softnorm"):
        sh = R[key]["shuffle"]
        n_beat = sum(sh[m]["p_median"] < .05 for m in mice)
        print(f"  {key:28s} {R[key]['median']:8.3f}   shuffle {np.median([sh[m]['median'] for m in mice]):8.3f}"
              f"   beats shuffle in {n_beat}/{len(mice)} mice")
    for key in [k for k in R if not k.startswith("M1")]:
        print(f"  {key:28s} {R[key]['median']:8.3f}   (p90 {R[key]['p90']:.3f})")
    m1 = R["M1 raw"]["per_mouse"]
    print("\nPaired by mouse vs M1 raw (positive = more tangled than M1):")
    for key in [k for k in R if not k.startswith("M1")]:
        d = np.array([R[key]["per_mouse"][m][0] - m1[m][0] for m in mice])
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        n_more = int(np.sum(d > 0))
        R[key]["vs_m1"] = dict(median_diff=float(np.median(d)), n_more=n_more, p=p)
        print(f"  {key:28s} median diff {np.median(d):+8.3f}   more tangled in {n_more}/{len(mice)} mice"
              f"   Wilcoxon p {p:.3f}")


def figure(res, mice):
    R = res["rows"]
    keys = (["M1 raw", "M1 softnorm", "muscles", "kinematics"] +
            [f"{c}|trained|{t}" for c, _, a in CONDS for t in a])
    fig, ax = plt.subplots(figsize=(17, 5.5))
    for j, k in enumerate(keys):
        ys = [R[k]["per_mouse"][m][0] for m in mice]
        col = "#111111" if k.startswith("M1") else "#9a9a9a" if k in ("muscles", "kinematics") \
            else {"rnn": "#2b8cbe", "gru_linear": "#4fa3d1", "pure_rnn": "#8c6bb1",
                  "mlp": "#d1660d"}[k.split("|")[2]]
        ax.scatter(j + np.linspace(-.15, .15, len(mice)), ys, s=22, color=col, zorder=3)
        ax.plot([j - .3, j + .3], [np.median(ys)] * 2, color="#222222", lw=2)
        u = k.replace("trained", "untrained")
        if "|" in k and u in R:
            yu = [R[u]["per_mouse"][m][0] for m in mice]
            ax.scatter(j + np.linspace(-.15, .15, len(mice)), yu, s=18, facecolor="white",
                       edgecolor=col, zorder=2)
        if k.startswith("M1"):
            sh = [R[k]["shuffle"][m]["median"] for m in mice]
            ax.scatter(j + np.linspace(-.15, .15, len(mice)), sh, s=18, marker="x",
                       color="#b4436c", zorder=2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("|trained|", "\n") for k in keys], fontsize=7, rotation=0)
    ax.set_ylabel("tangling, median over time (log)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.2, ls="--", axis="y")
    ax.set_title("Reach-averaged tangling, one dot per mouse · M1: x = its spike-shuffle · "
                 "networks: filled = trained, open = untrained", fontsize=11)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"tangling_compare.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Saved tangling_compare.png/.svg")


if __name__ == "__main__":
    main()
