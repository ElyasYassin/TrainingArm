"""
top_seed_tangling.py
====================
Tangling correlation with M1 for the top 3 seeds by mean p (seed_mean_p.json):
cue-only GRU+MLP seed 123, cue-only GRU+linear seed 89, cue-only GRU+MLP seed 42.
Per mouse: Spearman across reaches of per-reach tangling (M1 default smoothing
and 2x smoothing) and the across-mouse values. Untrained versions of the same
seeds shown alongside.

Output: top_seed_tangling.json, figures_mouse_ephys/top_seed_tangling.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python top_seed_tangling.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, rangenorm, inputs_for                # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

TOP = [("cue", "rnn", 123, "cue GRU+MLP s123"), ("cue", "gru_linear", 89, "cue GRU+lin s89"),
       ("cue", "rnn", 42, "cue GRU+MLP s42")]
T = lambda A: tangling(A, 6, 0.1, "median")                             # noqa: E731
OUT = HERE / "top_seed_tangling.json"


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
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]])
          for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    m1 = {"default": {}, "smooth2": {}}
    m1_avg = {}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        for lab, sig in (("default", SIG_BINS), ("smooth2", 2 * SIG_BINS)):
            R = [fast_resample(gaussian_filter1d(C / BIN, sig, axis=0))[:, ku] for C in Cs]
            m1[lab][m] = np.array([T(r) for r in R])
            if lab == "default":
                m1_avg[m] = T(np.mean(R, 0))

    res = {"mice": mice, "n": {m: len(gids[m]) for m in mice},
           "m1_avg": m1_avg, "nets": {}}
    for cond, tag, s, lab in TOP:
        for trained in (True, False):
            torch.manual_seed(s)
            np.random.seed(s)
            U0, _ = inputs_for(cond, Xm[mice[0]][:1])
            cls_tag = tag if trained else ("rnn" if tag == "gru_linear" else tag)
            n = CLS[cls_tag](U0.shape[-1], Mo).to(DEVICE)
            if trained:
                n.load_state_dict(torch.load(HERE / f"arch_{cond}_{tag}_seed{s}.pt",
                                             map_location=DEVICE, weights_only=True))
            n.eval()
            per, avg = {}, {}
            for m in mice:
                U, off = inputs_for(cond, Xm[m])
                with torch.no_grad():
                    H = n.rnn(torch.from_numpy(U).to(DEVICE))[0].cpu().numpy()[:, off:]
                Hs = [resample(h) for h in H]
                per[m] = np.array([T(rangenorm(h)) for h in Hs])
                avg[m] = T(rangenorm(np.mean(Hs, 0)))
            d = {"per_reach": {m: per[m].tolist() for m in mice}, "avg": avg}
            for k in ("default", "smooth2"):
                d[f"rho_{k}"] = {m: float(spearmanr(m1[k][m], per[m]).correlation) for m in mice}
            x = np.log([m1_avg[m] for m in mice])
            y = np.log([avg[m] for m in mice])
            d["mouse_r"] = float(np.corrcoef(x, y)[0, 1])
            res["nets"][f"{lab}|{'trained' if trained else 'untrained'}"] = d
    res["m1_per_reach"] = {k: {m: v.tolist() for m, v in m1[k].items()} for k in m1}
    json.dump(res, OUT.open("w"), indent=1)

    print(f"Per-mouse Spearman rho, per-reach tangling network vs M1   (n reaches: "
          + " ".join(f"M{m}={res['n'][m]}" for m in mice) + ")")
    print(f"{'network':30s}{'M1 smoothing':>13s}" + "".join(f"{'M' + m:>8s}" for m in mice)
          + f"{'mean':>8s}{'pos':>6s}   across-mouse r")
    for key, d in res["nets"].items():
        for k in ("default", "smooth2"):
            r = [d[f"rho_{k}"][m] for m in mice]
            print(f"{key:30s}{k:>13s}" + "".join(f"{v:+8.2f}" for v in r)
                  + f"{np.mean(r):+8.2f}{sum(v > 0 for v in r):>4d}/6"
                  + (f"   {d['mouse_r']:+.2f}" if k == "default" else ""))
    figure(res, mice)


def figure(res, mice):
    keys = [k for k in res["nets"] if k.endswith("|trained")]
    fig, axes = plt.subplots(len(keys), len(mice) + 1, figsize=(2.6 * (len(mice) + 1), 2.6 * len(keys)))
    cols = plt.cm.tab10(np.arange(len(mice)))
    for i, key in enumerate(keys):
        d = res["nets"][key]
        for j, m in enumerate(mice):
            ax = axes[i, j]
            x = rankdata(res["m1_per_reach"]["smooth2"][m]) / res["n"][m]
            y = rankdata(d["per_reach"][m]) / res["n"][m]
            ax.scatter(x, y, s=10, color=cols[j], alpha=.7)
            ax.set_title(f"M{m}  rho {d['rho_smooth2'][m]:+.2f}", fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{key.split('|')[0]}\nnetwork rank", fontsize=8.5)
            if i == len(keys) - 1:
                ax.set_xlabel("M1 rank (2x smooth)", fontsize=8)
        ax = axes[i, -1]
        x = [res["m1_avg"][m] for m in mice]
        y = [d["avg"][m] for m in mice]
        ax.scatter(x, y, color=cols, s=30)
        for m, a, b in zip(mice, x, y):
            ax.annotate(f"M{m}", (a, b), fontsize=7)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"across mice r {d['mouse_r']:+.2f}", fontsize=8.5)
        ax.set_xlabel("M1 avg tangling", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle("Top-3 seeds: per-reach tangling rank, network vs M1, within each mouse "
                 "(+ reach-averaged tangling across mice, right)", fontsize=10.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"top_seed_tangling.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved top_seed_tangling.png/.svg")


if __name__ == "__main__":
    main()
