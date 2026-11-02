"""
cue_compare.py
==============
Do cue-only networks (arch_cue_train.py) have internal rotational dynamics that
kinematics-driven networks lack?

Systems, all on the same 6 mice / 203 v2 reaches and the same movement window
(resampled to T=50):

  cue trained       arch_cue_{tag}_seed{N}.pt, hidden states after the go cue
  cue untrained     same classes and seeds, never trained, same cue inputs
                    (untrained RNN == untrained GRU+linear: same GRU from the
                    same seed, so only rnn and pure_rnn are shown)
  kin trained       the original kinematics-driven arch_{tag}_seed{N}.pt
  kinematics        the 18-dim input of the kin-driven networks

Per system, per reach: the five reach_metrics, net turns, input R^2 (how much
of the trajectory is a moment-to-moment linear function of the kinematics) and
participation ratio. Per mouse: the same on the reach-AVERAGED trajectory.
Fixed-M1 averaged values and their spike-shuffle ranges (fixed_m1_compare.json)
are carried for reference only -- M1 does not beat its shuffle there.

Outputs:
    cue_compare.json
    figures_mouse_ephys/cue_compare.{png,svg}
    figures_mouse_ephys/cue_trajectories.{png,svg}

Run:  cd scripts/mouse_data && conda run -n myosuite python cue_compare.py
"""
from __future__ import annotations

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

from reach_all_metrics import METRICS, reach_metrics                   # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from arch_common import (MuscleRNN, MuscleGRULinear, MusclePureRNN,     # noqa: E402
                         MuscleMLP, DEVICE, load_reaches_by_mouse, neural_mice)
from arch_cue_train import cue_inputs, PREP                            # noqa: E402
from fixed_m1_compare import zs, turns_of                              # noqa: E402
from input_dominance import pcs, input_r2, part_ratio                  # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

CUE = json.load(open(HERE / "arch_cue_seeds.json"))
CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "pure_rnn": MusclePureRNN,
       "mlp": MuscleMLP}
LAB = {"rnn": "RNN", "gru_linear": "GRUlin", "pure_rnn": "pureRNN", "mlp": "MLP"}
COL = {"rnn": "#2b8cbe", "gru_linear": "#4fa3d1", "pure_rnn": "#8c6bb1", "mlp": "#d1660d"}
ALL = [("turns", "Net turns")] + METRICS + [("r2_in", "Input R²"), ("pr", "Dimensionality (PR)")]
OUT = HERE / "cue_compare.json"


def measure(A, kp):
    v = reach_metrics(A)
    return {**{mk: v[mk] for mk, _ in METRICS}, "turns": turns_of(A)[0],
            "r2_in": input_r2(A, kp), "pr": part_ratio(A)}


def batch_hidden(n, kind, Uc, Xk):
    """All reaches at once; same states as hidden_states() reach by reach."""
    if isinstance(n, MuscleMLP):
        return n._hidden(Xk).cpu().numpy()
    out, _ = n.rnn(Uc if kind == "cue" else Xk)
    out = out.cpu().numpy()
    return out[:, PREP:] if kind == "cue" else out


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
    F, Mo = next(iter(bm[mice[0]].values()))[0].shape[1], \
        next(iter(bm[mice[0]].values()))[1].shape[1]

    nets = {}                                          # system -> list of (kind, model)
    for tag, d in CUE.items():
        for s in d:
            torch.manual_seed(int(s))
            np.random.seed(int(s))
            u = CLS[tag](2 * F + 1, Mo).to(DEVICE).eval()
            if tag != "gru_linear":
                nets.setdefault(f"cue untrained|{tag}", []).append(("cue", u))
            t = CLS[tag](2 * F + 1, Mo).to(DEVICE)
            t.load_state_dict(torch.load(HERE / f"arch_cue_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            nets.setdefault(f"cue trained|{tag}", []).append(("cue", t.eval()))
            k = CLS[tag](F, Mo).to(DEVICE)
            k.load_state_dict(torch.load(HERE / f"arch_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            nets.setdefault(f"kin trained|{tag}", []).append(("kin", k.eval()))
    systems = ["kinematics"] + sorted(nets, key=lambda k: (k.split("|")[0], k))
    print(f"{len(mice)} mice, {sum(map(len, gids.values()))} reaches · "
          f"{len(next(iter(CUE.values())))} seeds · systems: {systems}\n")

    per_reach = {s: [] for s in systems}
    averaged = {s: {} for s in systems}
    traj_show = {}
    for m in mice:
        X = np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]])
        Uc = torch.from_numpy(cue_inputs(X)).to(DEVICE)
        Xk = torch.from_numpy(X).to(DEVICE)
        kin = [np.asarray(wk[m][g]["kin"], float) for g in gids[m]]
        kps = [pcs(k) for k in kin]
        H = {"kinematics": [kin]}
        with torch.no_grad():
            for sysk, lst in nets.items():
                H[sysk] = []
                for kind, n in lst:
                    H[sysk].append([resample(h) for h in batch_hidden(n, kind, Uc, Xk)])
        for sysk, seeds in H.items():
            for i in range(len(gids[m])):
                vals = [measure(sd[i], kps[i]) for sd in seeds]
                per_reach[sysk].append({k: float(np.nanmedian([v[k] for v in vals]))
                                        for k in vals[0]})
            avg = [np.mean(sd, 0) for sd in seeds]
            kp_avg = pcs(np.mean(kin, 0))
            vals = [measure(a, kp_avg) for a in avg]
            averaged[sysk][m] = {k: float(np.nanmedian([v[k] for v in vals])) for k in vals[0]}
            traj_show[(m, sysk)] = avg[0]
        print(f"   M{m}: {len(gids[m])} reaches")

    fm = json.load(open(HERE / "fixed_m1_compare.json"))["per_mouse"]
    res = {"systems": systems, "cue_training": CUE, "per_reach": {}, "averaged": averaged}
    print(f"\n{'=' * 118}\nPER REACH (median over 203 reaches; networks: median over seeds first)"
          f"\n{'=' * 118}")
    head = f"{'system':26s}" + "".join(f"{l[:12]:>13s}" for _, l in ALL)
    print(head)
    for s in systems:
        d = {k: float(np.nanmedian([r[k] for r in per_reach[s]])) for k, _ in ALL}
        res["per_reach"][s] = d
        print(f"{s:26s}" + "".join(f"{d[k]:>13.3g}" for k, _ in ALL))
    print(f"\n{'=' * 118}\nREACH-AVERAGED, median over 6 mice\n{'=' * 118}")
    print(head)
    for s in systems:
        print(f"{s:26s}" + "".join(
            f"{np.median([averaged[s][m][k] for m in mice]):>13.3g}" for k, _ in ALL))
    print(f"{'M1 fixed (ref; fails shuffle)':26s}" + "".join(
        f"{np.median([fm[m]['m1_fixed'][k]['real'] for m in mice]):>13.3g}"
        if k in fm[mice[0]]["m1_fixed"] else f"{'':>13s}" for k, _ in ALL))
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")
    figures(res, traj_show, mice, systems, fm)


def style(s):
    kind, _, tag = s.partition("|")
    if s == "kinematics":
        return "#9a9a9a", "#9a9a9a", "kinematics"
    face = "white" if kind == "cue untrained" else COL[tag]
    edge = COL[tag]
    lab = {"cue trained": "cue", "cue untrained": "cue\nuntrained",
           "kin trained": "kin-driven"}[kind]
    return face, edge, f"{LAB[tag]}\n{lab}"


def figures(res, traj, mice, systems, fm):
    show = [("turns", "Net turns"), ("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
            ("tangling", "Tangling"), ("r2_in", "Input R²"), ("pr", "Dimensionality (PR)")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (k, lab) in zip(axes.flat, show):
        for j, s in enumerate(systems):
            face, edge, _ = style(s)
            ys = [res["averaged"][s][m][k] for m in mice]
            x = j + np.linspace(-.18, .18, len(mice))
            hatch_cue = s.startswith("cue trained")
            ax.scatter(x, ys, s=30 if hatch_cue else 22, color=face, edgecolor=edge,
                       lw=1.3, marker="D" if hatch_cue else "o", zorder=3)
            ax.plot([j - .28, j + .28], [np.median(ys)] * 2, color="#222222", lw=2, zorder=4)
        if k in fm[mice[0]]["m1_fixed"]:
            lo = np.median([fm[m]["m1_fixed"][k]["null_lo"] for m in mice])
            hi = np.median([fm[m]["m1_fixed"][k]["null_hi"] for m in mice])
            ax.axhspan(lo, hi, color="#f3d9e3", zorder=0,
                       label="M1 spike-shuffle range (median over mice)")
        if k == "tangling":
            ax.set_yscale("log")
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels([style(s)[2] for s in systems], fontsize=6.8)
        ax.set_title(f"{lab} — reach-averaged, one dot per mouse", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--", axis="y")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Cue-only networks (diamonds) vs cue-only untrained (open) vs "
                 "kinematics-driven trained (filled circles) vs kinematics", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"cue_compare.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)

    cols = [s for s in systems if s == "kinematics" or s.endswith("|rnn") or
            s.endswith("|pure_rnn")]
    fig, axes = plt.subplots(len(mice), len(cols), figsize=(2.4 * len(cols), 2.3 * len(mice)))
    for i, m in enumerate(mice):
        for j, s in enumerate(cols):
            ax = axes[i, j]
            t, P = turns_of(traj[(m, s)])
            _, edge, lab = style(s)
            ax.plot(P[:, 0], P[:, 1], color=edge, lw=1.7,
                    ls="--" if "untrained" in s else "-")
            ax.scatter(*P[0], s=18, color=edge, zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect("equal", "datalim")
            ax.text(.03, .03, f"{t:.2f} turns", transform=ax.transAxes, fontsize=7)
            if i == 0:
                ax.set_title(lab.replace("\n", " "), fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"M{m}", fontsize=9)
    fig.suptitle("Reach-averaged trajectories, top-2 PC plane, first seed · dot = movement "
                 "onset · dashed = untrained", fontsize=11)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"cue_trajectories.{ext}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("Saved cue_compare.png/.svg, cue_trajectories.png/.svg")


if __name__ == "__main__":
    main()
