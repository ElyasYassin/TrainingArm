"""
shared_rotation_seeds.py
========================
Seed check for the shared_rotation figure (which used the seed-42,
kinematics-driven GRU+MLP and MLP: arch_{rnn,mlp}_v2.pt, arch_train_v2.SEED=42).

For every seed (20), condition (kin, delay 50, cue) and architecture
(GRU+MLP, MLP; cue: GRU+MLP only), trained and untrained, recompute the
figure's measures per mouse on the same reaches (v2 kept, >= MIN_REACHES):
  turns     net turns of the reach-averaged trajectory in its top-2 PC plane
  xval r    cross-validated split-half reliability (mice with >= 8 reaches)
Seed performance = how close the network's turns are to M1's, per mouse
(median |turns_net - turns_M1|), plus across-mouse r of turns.
Strong vs weak seeds (top vs bottom 5) are compared on held-out task fit
(arch_seeds.json test MSE) and on tangling closeness to M1
(seed_distribution.json), to see whether "good-looking" seeds differ otherwise.

Output: shared_rotation_seeds.json, figures_mouse_ephys/shared_rotation_seeds.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python shared_rotation_seeds.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from shared_rotation_figure import zscored, analyse                    # noqa: E402
from rotation_timecourse import MIN_REACHES                            # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, inputs_for                           # noqa: E402
from cv_oof import hidden                                              # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
NETS = [("kin", "arch", "rnn"), ("kin", "arch", "mlp"),
        ("fb50only", "arch_fb50only", "rnn"), ("fb50only", "arch_fb50only", "mlp"),
        ("cue", "arch_cue", "rnn")]
LAB = {"kin": "kin-driven", "fb50only": "delay 50", "cue": "cue only", "rnn": "GRU+MLP", "mlp": "MLP"}
OUT = HERE / "shared_rotation_seeds.json"
FIG = HERE / "figures_mouse_ephys"


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {}
    for m in sorted(al, key=int):
        g = sorted(x for x in v2.get(m, {}) if x in keep and x in al[m] and x in wk.get(m, {}))
        if len(g) >= MIN_REACHES:
            gids[m] = g
    mice = list(gids)
    rng = np.random.default_rng(0)
    m1 = {m: analyse(np.stack([zscored(al[m][g]["m1_new"]) for g in gids[m]]), rng) for m in mice}
    m1t = np.array([m1[m][1] for m in mice])
    # sanity: the figure's seed-42 networks from traj_v2.pkl
    fig42 = {tag: np.array([analyse(np.stack([zscored(v2[m][g][tag]) for g in gids[m]]), rng)[1]
                            for m in mice]) for tag in ("rnn", "mlp")}
    del al, wk
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    print(f"mice {mice}; M1 turns {np.round(m1t, 2)}")
    print(f"figure (traj_v2, seed 42) turns: GRU+MLP {np.round(fig42['rnn'], 2)}  MLP {np.round(fig42['mlp'], 2)}")

    res = {"mice": mice, "m1_turns": m1t.tolist(), "fig42": {k: v.tolist() for k, v in fig42.items()}, "nets": {}}
    for cond, prefix, tag in NETS:
        for trained in (True, False):
            rows = []
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                net = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                if trained:
                    net.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                   map_location=DEVICE, weights_only=True))
                net.eval()
                t, r = [], []
                for m in mice:
                    U, off = inputs_for(cond, Xm[m])
                    with torch.no_grad():
                        H = hidden(net, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
                    _, tt, (_, rx) = analyse(np.stack([zscored(resample(h)) for h in H]), rng)
                    t.append(tt); r.append(rx)
                t, r = np.array(t), np.array(r)
                rows.append(dict(seed=s, turns=t.tolist(), xval=r.tolist(),
                                 dist=float(np.median(np.abs(t - m1t))),
                                 r_mice=float(pearsonr(t, m1t)[0]),
                                 rel=float(np.nanmedian(r))))
            res["nets"][f"{cond}|{'trained' if trained else 'untrained'}|{tag}"] = rows
        print(f"   {cond} {tag} done", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def report(res):
    from seed_distribution import load_scores
    seeds_info = json.load(open(HERE / "arch_seeds.json"))
    SC = load_scores()
    print(f"\n{'network':26s}{'|turns-M1| med':>16s}{'range':>16s}{'untr':>7s}{'r mice':>8s}{'untr':>7s}"
          f"{'rel':>6s}{'seed42 rank':>13s}")
    for key, rows in res["nets"].items():
        cond, tr, tag = key.split("|")
        if tr != "trained":
            continue
        u = res["nets"][f"{cond}|untrained|{tag}"]
        d = np.array([x["dist"] for x in rows]); du = np.array([x["dist"] for x in u])
        rk = 1 + int(np.sum(d < next(x["dist"] for x in rows if x["seed"] == 42)))
        print(f"{LAB[cond] + ' ' + LAB[tag]:26s}{np.median(d):16.3f}   [{d.min():.2f}, {d.max():.2f}]"
              f"{np.median(du):7.3f}{np.mean([x['r_mice'] for x in rows]):+8.2f}"
              f"{np.mean([x['r_mice'] for x in u]):+7.2f}{np.median([x['rel'] for x in rows]):6.2f}"
              f"{rk:>8d}/20")
        order = sorted(rows, key=lambda x: x["dist"])
        strong, weak = [x["seed"] for x in order[:5]], [x["seed"] for x in order[-5:]]
        print(f"     strong seeds {strong}  weak seeds {weak}")
        # do strong seeds differ on anything else? (Spearman over all 20 seeds + top/bottom 5)
        d_by = {x["seed"]: x["dist"] for x in rows}
        other = {k: dict(zip(SEEDS, v)) for k, v in SC[f"{cond}|trained|{tag}"].items()}
        if cond == "kin":
            other["test_mse"] = {int(s): v["test"] for s, v in seeds_info["results"][tag].items()
                                 if s.isdigit()}
        parts = []
        for k, v in other.items():
            rho = spearmanr([d_by[s] for s in SEEDS], [v[s] for s in SEEDS]).correlation
            a, b = [v[s] for s in strong], [v[s] for s in weak]
            parts.append(f"{k} rho {rho:+.2f} (strong {np.mean(a):+.3g} / weak {np.mean(b):+.3g}, "
                         f"p {mannwhitneyu(a, b).pvalue:.2f})")
        print("     vs |turns-M1|: " + "\n                      ".join(parts))


def figure(res):
    mice = res["mice"]
    keys = [k for k in res["nets"] if "|trained|" in k]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    for i, k in enumerate(keys):
        cond, _, tag = k.split("|")
        tr = [x["dist"] for x in res["nets"][k]]
        un = [x["dist"] for x in res["nets"][f"{cond}|untrained|{tag}"]]
        ax.scatter([i - .15] * 20, un, s=10, color="0.6")
        ax.scatter([i + .15] * 20, tr, s=10, color="C0")
        s42 = next(x["dist"] for x in res["nets"][k] if x["seed"] == 42)
        ax.scatter([i + .15], [s42], s=60, facecolor="none", edgecolor="red", lw=1.5)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{LAB[k.split('|')[0]]}\n{LAB[k.split('|')[2]]}" for k in keys], fontsize=8)
    ax.set_ylabel("median |turns_net - turns_M1| over mice")
    ax.set_title("How close each seed's rotation extent is to M1\n(grey untrained, blue trained, red ring = seed 42 used in the figure)",
                 fontsize=9.5)
    ax = axes[1]
    x = np.arange(len(mice))
    ax.plot(x, res["m1_turns"], "o-", color="k", lw=2.5, label="M1")
    k = "kin|trained|rnn"
    for r in res["nets"][k]:
        ax.plot(x, r["turns"], "-", color="C0", alpha=.25, lw=1)
    ax.plot(x, res["fig42"]["rnn"], "-", color="red", lw=1.8, label="figure net (seed 42, GRU+MLP)")
    ax.set_xticks(x); ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("net turns"); ax.set_title("Kin-driven GRU+MLP: all 20 seeds (blue) vs M1", fontsize=9.5)
    ax.legend(fontsize=8)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"shared_rotation_seeds.{ext}", dpi=140, bbox_inches="tight")
    print("\nsaved figures_mouse_ephys/shared_rotation_seeds.png/.svg")


if __name__ == "__main__":
    main()
