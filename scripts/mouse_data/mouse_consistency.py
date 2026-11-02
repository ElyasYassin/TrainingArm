"""
mouse_consistency.py
====================
Which individual mice sit where M1 puts them, consistently across metrics and
across trained networks?

The across-mouse correlations are null, but a null correlation does not mean
every mouse is misplaced -- a few animals could be reliably in the right place
while the rest scramble the ordering. This asks that question per mouse.

For every (metric, network) pair:
    gap = |rank of the mouse in the network  -  rank of the mouse in M1|
averaged over all networks and metrics to give one number per mouse.

THE NULL MUST BE CONDITIONED ON M1 RANK. Under a random model ordering, the
expected gap for a mouse M1 puts at rank 1 or 8 is larger than for one it puts
in the middle -- an extreme mouse has more room to be wrong. So the null is
built per mouse by permuting the model ranks and recording that mouse's gap,
which automatically respects its M1 position. Comparing raw gaps between mice
without this correction would make middle-ranked mice look reliable.

Also reported: the SIGNED deviation (model rank minus M1 rank), averaged the
same way, which says whether a mouse is systematically ranked too high or too
low rather than just far away.

Both estimators are run:
    report     granularity_full.pkl  -- 3 metrics, 60 networks, 8-reach jPCA fits
    per-reach  permouse_from_reaches.json -- 5 metrics, 80 networks

Outputs:
    mouse_consistency.json
    figures_mouse_ephys/mouse_consistency_{estimator}.png

Run:  cd scripts/mouse_data && conda run -n myosuite python mouse_consistency.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

HERE = Path(__file__).parent
OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
NPERM = 20000
MCOL = {"49": "#1f77b4", "56": "#ff7f0e", "58": "#2ca02c", "59": "#d62728",
        "97": "#9467bd", "159": "#8c564b", "164": "#e377c2", "271": "#7f7f7f"}

REPORT_ARCH = [("gru_linear", "GRU + linear"), ("pure_rnn", "vanilla RNN"),
               ("mlp", "feedforward")]
REPORT_MET = [("r2_skew", "R2_skew"), ("tangling", "Tangling"),
              ("circ", "Circulation")]
REACH_ARCH = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
              ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
REACH_MET = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
             ("antisym", "Antisymmetry"), ("circ", "Circulation"),
             ("tangling", "Tangling")]


def load_report():
    draws = pickle.load(open(HERE / "granularity_full.pkl", "rb"))["per-mouse"]["draws"]
    mice = sorted({m for d in draws for m in d}, key=int)
    keys = [mk for mk, _ in REPORT_MET]
    avg = {}
    for m in mice:
        pres = [d[m] for d in draws if m in d]
        avg[m] = {s: {k: float(np.nanmean([p[s][k] for p in pres if k in p[s]]))
                      for k in keys} for s in pres[0]}

    def get(sysk, mk):
        return np.array([avg[m][sysk][mk] for m in mice], float)
    nets = [f"{t}|{s}" for t, _ in REPORT_ARCH for s in SEEDS]
    return mice, REPORT_MET, REPORT_ARCH, nets, get


def load_reach():
    d = json.load(open(HERE / "permouse_from_reaches.json"))
    mice = d["mice"]

    def get(sysk, mk):
        return np.array([d["levels"][m][sysk][mk]["median"] for m in mice], float)
    nets = [f"{t}|{s}" for t, _ in REACH_ARCH for s in SEEDS]
    return mice, REACH_MET, REACH_ARCH, nets, get


def analyse(mice, metrics, arches, nets, get, rng):
    n = len(mice)
    gaps, signed = [], []          # (metric, net, mouse)
    per_metric = {}
    per_arch = {}
    for mk, _ in metrics:
        m1r = rankdata(get("m1", mk))
        g_m, s_m = [], []
        for net in nets:
            mr = rankdata(get(net, mk))
            g_m.append(np.abs(mr - m1r))
            s_m.append(mr - m1r)
        g_m, s_m = np.array(g_m), np.array(s_m)
        gaps.append(g_m)
        signed.append(s_m)
        per_metric[mk] = g_m.mean(0)
        for tag, _ in arches:
            idx = [i for i, net in enumerate(nets) if net.startswith(tag + "|")]
            per_arch.setdefault(tag, {})[mk] = g_m[idx].mean(0)
    gaps = np.concatenate(gaps, axis=0)        # (metric*net, mouse)
    signed = np.concatenate(signed, axis=0)
    obs = gaps.mean(0)
    obs_signed = signed.mean(0)

    # NULL -- the networks are NOT independent of each other (they agree on the
    # ordering far more than they agree with M1), so permuting each network's
    # ranks separately would give a null that averages 60-80 independent draws
    # and is absurdly tight. Instead permute the MOUSE LABELS once per draw and
    # apply that single relabelling to M1 across every metric, which preserves
    # both the network-to-network dependence and each metric's structure.
    m1ranks = np.array([rankdata(get("m1", mk)) for mk, _ in metrics])   # (met, mouse)
    model_ranks = []                                                     # (met, net, mouse)
    for mi, (mk, _) in enumerate(metrics):
        model_ranks.append(np.array([rankdata(get(net, mk)) for net in nets]))
    model_ranks = np.array(model_ranks)
    n_draw = gaps.shape[0]

    null = np.empty((NPERM, n))
    for b in range(NPERM):
        perm = rng.permutation(n)                 # one relabelling, all metrics
        acc = np.abs(model_ranks - m1ranks[:, None, perm])      # (met, net, mouse)
        null[b] = acc.reshape(-1, n).mean(0)
    p_low = np.array([float(np.mean(null[:, i] <= obs[i] + 1e-12)) for i in range(n)])
    p_high = np.array([float(np.mean(null[:, i] >= obs[i] - 1e-12)) for i in range(n)])
    p = p_low
    return dict(mice=mice, obs=obs, obs_signed=obs_signed, p=p,
                p_high=p_high, null_mean=null.mean(0), null_sd=null.std(0),
                per_metric=per_metric, per_arch=per_arch, n_draws=n_draw)


def figure(res, metrics, arches, label, stem):
    mice = res["mice"]
    n = len(mice)
    order = np.argsort(res["obs"])
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2),
                             gridspec_kw={"width_ratios": [1.15, 1.25, 1.0]})

    # (a) mean gap vs its own null
    ax = axes[0]
    for j, i in enumerate(order):
        m = mice[i]
        ax.scatter(j, res["obs"][i], s=110, color=MCOL[m], lw=0, zorder=4)
        ax.plot([j - .3, j + .3], [res["null_mean"][i]] * 2, color="#555",
                lw=1.8, ls="--", zorder=3)
        ax.annotate(f"p={res['p'][i]:.2f}", (j, res["obs"][i]), fontsize=7.5,
                    xytext=(0, 11), textcoords="offset points", ha="center",
                    color="#333", fontweight="bold" if res["p"][i] < .05 else "normal")
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"M{mice[i]}" for i in order], fontsize=9)
    ax.set_ylabel("mean |rank gap| vs M1", fontsize=9.5)
    ax.set_title("per mouse, averaged over every metric x network\n"
                 "dashed = that mouse's own chance level (conditioned on its M1 rank)",
                 fontsize=10)

    # (b) per metric heat
    ax = axes[1]
    M = np.array([res["per_metric"][mk] for mk, _ in metrics])
    im = ax.imshow(M[:, order], cmap="RdBu_r", aspect="auto",
                   vmin=0, vmax=max(3.0, M.max()))
    for r in range(M.shape[0]):
        for c, i in enumerate(order):
            ax.text(c, r, f"{M[r, i]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if M[r, i] > 2.6 else "#222")
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"M{mice[i]}" for i in order], fontsize=8.5)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([ml for _, ml in metrics], fontsize=9)
    ax.set_title("mean |rank gap| by metric\nlow = that mouse lands where M1 puts it",
                 fontsize=10)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02)

    # (c) signed deviation
    ax = axes[2]
    for j, i in enumerate(order):
        m = mice[i]
        ax.scatter(res["obs_signed"][i], j, s=110, color=MCOL[m], lw=0, zorder=4)
    ax.axvline(0, color="#3a4149", lw=1.2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"M{mice[i]}" for i in order], fontsize=9)
    ax.set_xlabel("mean signed deviation (model rank − M1 rank)", fontsize=9)
    ax.set_title("direction of the error\n< 0 = models rank it lower than M1 does",
                 fontsize=10)

    for ax_ in axes:
        ax_.grid(alpha=.2, ls="--")
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=8)
    fig.suptitle(f"Is any mouse consistently placed where M1 puts it?  —  {label}\n"
                 f"{res['n_draws']} (metric x network) rankings per mouse · "
                 f"{NPERM} permutations", fontsize=12.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg")


def main():
    rng = np.random.default_rng(0)
    out = {}
    for name, loader, label in (
            ("report", load_report, "report estimator (3 metrics x 60 networks)"),
            ("reach", load_reach, "per-reach estimator (5 metrics x 80 networks)")):
        mice, metrics, arches, nets, get = loader()
        res = analyse(mice, metrics, arches, nets, get, rng)
        print(f"\n=== {label} ===")
        print(f"{'mouse':8s}{'mean gap':>10}{'chance':>9}{'p':>8}{'signed':>9}   "
              + "".join(f"{ml:>13s}" for _, ml in metrics))
        for i, m in enumerate(res["mice"]):
            row = (f"M{m:<7}{res['obs'][i]:>10.2f}{res['null_mean'][i]:>9.2f}"
                   f"{res['p'][i]:>8.3f}{res['obs_signed'][i]:>+9.2f}   ")
            row += "".join(f"{res['per_metric'][mk][i]:>13.2f}" for mk, _ in metrics)
            print(row + ("  *" if res["p"][i] < 0.05 else ""))
        figure(res, metrics, arches, label, f"mouse_consistency_{name}")
        def conv(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, dict):
                return {kk: conv(vv) for kk, vv in o.items()}
            if isinstance(o, (np.floating, np.integer)):
                return float(o)
            return o
        out[name] = conv(res)
    json.dump(out, (HERE / "mouse_consistency.json").open("w"), indent=1)
    print("\nwrote mouse_consistency.json")


if __name__ == "__main__":
    main()
