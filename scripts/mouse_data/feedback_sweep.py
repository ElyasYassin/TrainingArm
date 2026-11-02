"""
feedback_sweep.py
=================
From all sensory feedback to none: how do a network's dynamics, and its
resemblance to M1, change as the kinematic feedback gets later and then
disappears?

Conditions (same 3 recurrent architectures, 20 seeds, same split):
    kin      kinematics-driven (arch_seeds.py): the movement at every step, 0 ms
    fb25     cue + kinematics delayed 25 ms   (arch_cue_train.py --delay-ms 25)
    fb50     cue + kinematics delayed 50 ms
    fb100    cue + kinematics delayed 100 ms
    cue      cue only, no feedback            (arch_cue_train.py)
    fb25only / fb50only / fb100only
             kinematics delayed 25 / 50 / 100 ms and NOTHING else -- no cue
             (arch_cue_train.py --no-cue); the MLP is included here and in kin
Each condition also has its untrained partner (same classes and seeds, same
inputs, never trained). Untrained GRU+MLP head == untrained GRU+linear (same GRU
from the same seed), so the untrained GRU is reported once.

Per condition x architecture, on the 6 mice / 203 v2 reaches, movement window,
resampled to T=50:
    fit        test R^2 (from the training JSONs)
    dynamics   per-reach medians of Complex-eig, Antisymmetry, R2_skew, Tangling,
               input R^2 (kinematics -> trajectory) and participation ratio
    shape      Procrustes similarity (top 2 PCs) of each mouse's reach-averaged
               trajectory to the fixed-M1 average, and to N_SHUF spike-shuffled
               M1 averages. The informative comparison is ACROSS conditions
               (does M1 match one condition better than another?), since any
               smooth trajectory matches real M1 better than jagged shuffled M1.
The kinematics themselves are carried as a reference system.

Outputs:
    feedback_sweep.json
    figures_mouse_ephys/feedback_sweep.{png,svg}

Resumable: rows already in feedback_sweep.json are skipped. --conds picks a
subset. The large pickles are released once the reach data is extracted
(the first full run was stopped by the system for low memory).

Run:  cd scripts/mouse_data && conda run -n myosuite python feedback_sweep.py [--conds kin,fb25only,...]
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import reach_metrics                            # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from arch_common import (MuscleRNN, MuscleGRULinear, MusclePureRNN,     # noqa: E402
                         MuscleMLP, MuscleLSTM, DEVICE, load_reaches_by_mouse, neural_mice)
from arch_cue_train import cue_inputs, delayed_only_inputs, PREP       # noqa: E402
from fixed_m1_compare import zs, m1_counts, m1_fixed, shuffle_counts   # noqa: E402
from input_dominance import pcs, input_r2, part_ratio                  # noqa: E402
from trajectory_similarity import shape_similarity                     # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN,
       "mlp": MuscleMLP, "lstm": MuscleLSTM}
ALAB = {"rnn": "GRU + MLP head", "gru_linear": "GRU + linear", "pure_rnn": "vanilla RNN",
        "mlp": "feedforward MLP", "lstm": "LSTM"}
ACOL = {"rnn": "#2b8cbe", "gru_linear": "#4fa3d1", "pure_rnn": "#8c6bb1", "mlp": "#d1660d",
        "lstm": "#1b9e77"}
# name, feedback delay in ms (0 = kinematics-driven, None = cue only), ckpt prefix
CONDS = [("kin", 0, "arch"), ("fb25", 25, "arch_cue_fb25"), ("fb50", 50, "arch_cue_fb50"),
         ("fb100", 100, "arch_cue_fb100"), ("cue", None, "arch_cue"),
         ("fb25only", 25, "arch_fb25only"), ("fb50only", 50, "arch_fb50only"),
         ("fb100only", 100, "arch_fb100only"), ("fb150only", 150, "arch_fb150only")]
CLAB = {"kin": "0 ms\n(kin-driven)", "fb25": "25 ms", "fb50": "50 ms", "fb100": "100 ms",
        "cue": "none\n(cue only)"}
CLAB.update({"fb25only": "25 ms", "fb50only": "50 ms", "fb100only": "100 ms",
             "fb150only": "150 ms"})
DYN = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"), ("r2_skew", "R2_skew"),
       ("tangling", "Tangling"), ("r2_in", "Input R²"), ("pr", "Dimensionality (PR)")]
N_SHUF = 20
OUT = HERE / "feedback_sweep.json"
rng = np.random.default_rng(5)


def top2(A):
    Z = zs(A)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:2].T


def inputs_for(cond, delay, X):
    if cond == "kin":
        return X
    if cond.endswith("only"):
        return delayed_only_inputs(X, delay)
    return cue_inputs(X, delay)


def archs_for(cond, prefix=None):
    """MLP only where the input varies in time (kin-driven, delay-only); LSTM only
    where its checkpoints exist."""
    out = [t for t in CLS if t != "mlp" or cond == "kin" or cond.endswith("only")]
    if prefix is not None:
        out = [t for t in out if t != "lstm" or (HERE / f"{prefix}_lstm_seed{SEEDS[0]}.pt").exists()]
    return out


def hidden_batch(n, U):
    if isinstance(n, MuscleMLP):
        return n._hidden(U)
    return n.rnn(U)[0]


def fit_r2(cond, tag):
    try:
        return _fit_r2(cond, tag)
    except (KeyError, FileNotFoundError):      # e.g. LSTM has no kin baseline entry
        return None


def _fit_r2(cond, tag):
    if cond == "kin":
        d = json.load(open(HERE / "training_baselines.json"))
        return {"rnn": d["RNN"], "gru_linear": d["GRUlin"],
                "pure_rnn": d["pureRNN"], "mlp": d["MLP"]}[tag]["test_median"]
    if cond == "kin" and tag == "mlp":
        return json.load(open(HERE / "training_baselines.json"))["MLP"]["test_median"]
    name = ("arch_cue_seeds.json" if cond == "cue" else
            f"arch_{cond}_seeds.json" if cond.endswith("only") else
            f"arch_cue_{cond}_seeds.json")
    return float(np.median([v["test_r2"] for v in json.load(open(HERE / name))[tag].values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(c for c, _, _ in CONDS))
    ap.add_argument("--n-seeds", type=int, default=len(SEEDS),
                    help="first N seeds only (each row records how many it used)")
    args = ap.parse_args()
    want = args.conds.split(",")
    seeds = SEEDS[:args.n_seeds]
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]])
          for m in mice}
    kin = {m: [np.asarray(wk[m][g]["kin"], float) for g in gids[m]] for m in mice}
    kps = {m: [pcs(k) for k in kin[m]] for m in mice}
    Mo = next(iter(bm[mice[0]].values()))[1].shape[1]
    del al, wk, bm                       # the big pickles are no longer needed
    gc.collect()

    print("M1 averages (fixed) and shuffles ...")
    m1avg, m1sh = {}, {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        m1avg[m] = top2(m1_fixed(Cs, ku))
        m1sh[m] = [top2(m1_fixed([shuffle_counts(C) for C in Cs], ku)) for _ in range(N_SHUF)]

    def shape(avg_by_mouse):
        real = [shape_similarity(m1avg[m], top2(avg_by_mouse[m]))[0] for m in mice]
        sh = [np.median([shape_similarity(S, top2(avg_by_mouse[m]))[0] for S in m1sh[m]])
              for m in mice]
        return real, sh

    res = json.load(open(OUT)) if OUT.exists() else {"mice": mice, "rows": {}}
    print(f"resuming: {len(res['rows'])} rows already saved")

    def record(key, per_reach, avgs, fit=None):
        d = {k: float(np.nanmedian([r[k] for r in per_reach])) for k, _ in DYN}
        real, sh = shape(avgs)
        d.update(shape_real=float(np.median(real)), shape_shuf=float(np.median(sh)),
                 shape_real_mice=real, shape_shuf_mice=sh, fit=fit)
        res["rows"][key] = d
        print(f"   {key:28s} " + " ".join(f"{k}={d[k]:.3g}" for k, _ in DYN)
              + f"  shape real {d['shape_real']:.3f} shuf {d['shape_shuf']:.3f}"
              + ("" if fit is None else f"  fit {fit:.3f}"))

    # kinematics reference
    pr_ = []
    for m in mice:
        for A, kp in zip(kin[m], kps[m]):
            v = reach_metrics(A)
            pr_.append({**v, "r2_in": input_r2(A, kp), "pr": part_ratio(A)})
    if "kinematics" not in res["rows"]:
        record("kinematics", pr_, {m: np.mean(kin[m], 0) for m in mice})

    for cond, delay, prefix in CONDS:
        if cond not in want:
            continue
        F_in = Xm[mice[0]].shape[-1] if cond == "kin" else \
            inputs_for(cond, delay, Xm[mice[0]][:1]).shape[-1]
        U = {m: torch.from_numpy(inputs_for(cond, delay, Xm[m])).to(DEVICE) for m in mice}
        for trained in (True, False):
            for tag in archs_for(cond, prefix):
                if not trained and tag == "gru_linear":
                    continue
                key = f"{cond}|{'trained' if trained else 'untrained'}|{tag}"
                if key in res["rows"]:
                    continue
                per_reach, avgs = [], {m: [] for m in mice}
                seed_vals = {m: [[] for _ in gids[m]] for m in mice}
                for s in seeds:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    n = CLS[tag](F_in, Mo).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    for m in mice:
                        with torch.no_grad():
                            H = hidden_batch(n, U[m])
                        H = H.cpu().numpy()
                        if cond != "kin":
                            H = H[:, PREP:]
                        H = [resample(h) for h in H]
                        avgs[m].append(np.mean(H, 0))
                        for i, (h, kp) in enumerate(zip(H, kps[m])):
                            v = reach_metrics(h)
                            seed_vals[m][i].append({**v, "r2_in": input_r2(h, kp),
                                                    "pr": part_ratio(h)})
                for m in mice:
                    for sv in seed_vals[m]:
                        per_reach.append({k: float(np.nanmedian([x[k] for x in sv]))
                                          for k, _ in DYN})
                # shape: median over seeds of each seed's averaged trajectory similarity
                first = {m: avgs[m][0] for m in mice}
                record(key, per_reach, first, fit_r2(cond, tag) if trained else None)
                # seed-robust shape: all seeds
                sims = [[shape_similarity(m1avg[m], top2(a))[0] for a in avgs[m]] for m in mice]
                res["rows"][key]["shape_real_allseeds"] = float(np.median(sims))
                res["rows"][key]["n_seeds"] = len(seeds)
                json.dump(res, OUT.open("w"), indent=1)
                del per_reach, avgs, seed_vals
                gc.collect()
    print(f"wrote {OUT.name}")
    figure(res)


def figure(res):
    R = res["rows"]
    conds = [c for c, _, _ in CONDS]
    panels = [("fit", "Test R² (muscles)")] + DYN[:4] + [("r2_in", "Input R²"),
                                                         ("shape_real_allseeds",
                                                          "Shape similarity to M1 (averaged)")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6))
    for ax, (k, lab) in zip(axes.flat, panels):
        x = np.arange(len(conds))
        for tag in CLS:
            y = [R.get(f"{c}|trained|{tag}", {}).get(k, np.nan) for c in conds]
            ax.plot(x, y, "-o", color=ACOL[tag], lw=2, ms=6, label=f"{ALAB[tag]} trained")
            if tag != "gru_linear" and k != "fit":
                yu = [R.get(f"{c}|untrained|{tag}", {}).get(k, np.nan) for c in conds]
                ax.plot(x, yu, "--o", color=ACOL[tag], lw=1.2, ms=5, mfc="white",
                        label=f"{'GRU' if tag == 'rnn' else ALAB[tag]} untrained")
        if k in R["kinematics"] and k != "fit":
            ax.axhline(R["kinematics"][k], color="#9a9a9a", ls=":", lw=1.5, label="kinematics")
        if k == "tangling":
            ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([CLAB[c] for c in conds], fontsize=8)
        ax.set_title(lab, fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--")
    axes.flat[0].legend(fontsize=7, frameon=False)
    axes.flat[len(panels) - 1].legend(fontsize=7, frameon=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.suptitle("Feedback delay sweep: from the movement supplied at every step (left) to "
                 "no feedback at all (right)\nsolid = trained · dashed/open = untrained · "
                 "per-reach medians over 203 reaches, median over 20 seeds", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"feedback_sweep.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Saved feedback_sweep.png/.svg")


if __name__ == "__main__":
    main()
