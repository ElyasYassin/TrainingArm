"""
coarse_step_analysis.py
=======================
Tangling and fit of the networks retrained at a coarser time step
(coarse_step_train.py), next to the original 3.79 ms networks: is the gated >
vanilla RNN gap a sequence-length effect?

Same pipeline as tangling_seed_report.py: 6 mice, v2 reaches, movement-period
hidden states, per-reach resample to 50 points, average over the mouse's
reaches, range-normalise, Russo tangling (6 PCs, eps 0.1, median Q).

  step x1      original networks (arch_fb50only_*, arch_cue_*)
  step x2, x4  retrained networks (*_dt2_*, *_dt4_*), inputs subsampled to match
  control      the x1 trained networks with their hidden states subsampled by K
               before the resample to 50, so any effect of interpolating a
               shorter trajectory shows up there too

Pre-specified test (fixed before results): delay 50, log tangling ratio
vanilla RNN / GRU+MLP per seed, step x4 vs x1, Wilcoxon paired by seed. If the
step size drives the gap, the ratio falls toward 1 (log ratio toward 0).
Secondary: same at x2; cue-only test R^2 gap vanilla vs GRU+MLP across steps.

Output: coarse_step.json, figures_mouse_ephys/coarse_step.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python coarse_step_analysis.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import arch_cue_train as act                                           # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, rangenorm                            # noqa: E402
from tangling_robust import tangling, build_cache                      # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
FACTORS = [1, 2, 4]
FINE = dict(PREP=act.PREP, GO_WIDTH=act.GO_WIDTH, STEP_MS=act.STEP_MS)
CONDS = {"fb50only": ["rnn", "gru_linear", "pure_rnn", "lstm", "mlp"],
         "cue": ["rnn", "gru_linear", "pure_rnn", "lstm"]}
LAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "lstm": "LSTM", "mlp": "MLP"}
COL = {"rnn": "#2b8cbe", "gru_linear": "#7bccc4", "pure_rnn": "#8856a7", "lstm": "#31a354", "mlp": "#d95f0e"}
T_ARGS = (6, 0.1, "median")
OUT = HERE / "coarse_step.json"
FIG = HERE / "figures_mouse_ephys"


def set_step(k):
    act.PREP = FINE["PREP"] // k
    act.GO_WIDTH = max(1, round(FINE["GO_WIDTH"] / k))
    act.STEP_MS = FINE["STEP_MS"] * k


def inputs(cond, X):
    return act.delayed_only_inputs(X, 50) if cond == "fb50only" else act.cue_inputs(X)


def prefix(cond, k):
    return f"arch_{cond}" + ("" if k == 1 else f"_dt{k}")


def hidden(net, tag, U):
    with torch.no_grad():
        Ut = torch.from_numpy(U).to(DEVICE)
        return (net._hidden(Ut) if tag == "mlp" else net.rnn(Ut)[0]).cpu().numpy()


def mouse_tangling(H, sub=1):
    """H: (reaches, T, units) movement-period hidden states -> tangling of the
    mouse's reach-averaged trajectory (optionally subsampled by `sub` first)."""
    return tangling(rangenorm(np.mean([resample(h[::sub]) for h in H], 0)), *T_ARGS)


def compute(mice, Xm, Mo):
    res = {}
    for k in FACTORS:
        set_step(k)
        Xk = {m: X[:, ::k] for m, X in Xm.items()}
        for cond, archs in CONDS.items():
            for tag in archs:
                for trained in (True, False):
                    if not trained and tag == "gru_linear":
                        continue                     # untrained GRU+lin == untrained GRU+MLP
                    key = f"x{k}|{cond}|{tag}|{'trained' if trained else 'untrained'}"
                    res[key] = {}
                    ctrl = {f: {} for f in FACTORS[1:]} if (k == 1 and trained) else None
                    for s in SEEDS:
                        torch.manual_seed(s)
                        np.random.seed(s)
                        net = CLS[tag](inputs(cond, Xk[mice[0]][:1]).shape[-1], Mo).to(DEVICE)
                        if trained:
                            net.load_state_dict(torch.load(HERE / f"{prefix(cond, k)}_{tag}_seed{s}.pt",
                                                           map_location=DEVICE, weights_only=True))
                        net.eval()
                        H = {m: hidden(net, tag, inputs(cond, Xk[m]))[:, act.PREP:] for m in mice}
                        res[key][s] = [mouse_tangling(H[m]) for m in mice]
                        if ctrl is not None:
                            for f in ctrl:
                                ctrl[f][s] = [mouse_tangling(H[m], f) for m in mice]
                    if ctrl is not None:
                        for f, v in ctrl.items():
                            res[f"x1sub{f}|{cond}|{tag}|trained"] = v
                    print(f"   {key} done", flush=True)
    set_step(1)
    return res


def fit_r2():
    out = {}
    for k in FACTORS:
        for cond in CONDS:
            f = HERE / f"{prefix(cond, k)}_seeds.json"
            d = json.load(open(f))
            for tag in CONDS[cond]:
                out[f"x{k}|{cond}|{tag}"] = {int(s): v["test_r2"] for s, v in d[tag].items()
                                             if int(s) in SEEDS}
    return out


def seed_level(per):
    """{seed: [per-mouse tangling]} -> array over SEEDS of the median over mice."""
    return np.array([np.median(per[s]) for s in SEEDS])


def main():
    c = build_cache()
    mice = c["mice"]
    m1 = np.array([tangling(c["sys"]["M1"][m], *T_ARGS) for m in mice])
    if OUT.exists() and "--recompute" not in sys.argv:
        saved = json.load(open(OUT))
        res = {k: {int(s): v for s, v in d.items()} for k, d in saved["tangling"].items()}
    else:
        bm = load_reaches_by_mouse(keep_mice=neural_mice())
        al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
        wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
        keep = keep_gids("v2")
        gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {}))
                for m in mice}
        del al, wk
        scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
        Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
        Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
        res = compute(mice, Xm, Mo)
    r2 = fit_r2()
    json.dump(dict(mice=mice, seeds=SEEDS, M1=m1.tolist(), tangling=res, test_r2=r2),
              OUT.open("w"), indent=1)
    report(res, r2, m1)
    figure(res, r2, m1)


def report(res, r2, m1):
    print(f"\nM1 tangling median {np.median(m1):.3f}")
    for cond, archs in CONDS.items():
        print(f"\n{cond}: tangling (median over seeds of median over mice) | test R2")
        print(f"   {'':12s}" + "".join(f"{'x' + str(k):>22s}" for k in FACTORS) + f"{'x1 sub2':>10s}{'x1 sub4':>10s}")
        for tag in archs:
            row = f"   {LAB[tag]:12s}"
            for k in FACTORS:
                t = seed_level(res[f"x{k}|{cond}|{tag}|trained"])
                u = res.get(f"x{k}|{cond}|{tag}|untrained")
                row += f"  {np.median(t):.3f} (u {np.median(seed_level(u)) if u else np.nan:.3f}) R2 " \
                       f"{np.median(list(r2[f'x{k}|{cond}|{tag}'].values())):.2f}"
            for f in FACTORS[1:]:
                row += f"{np.median(seed_level(res[f'x1sub{f}|{cond}|{tag}|trained'])):10.3f}"
            print(row)

    print("\nPRE-SPECIFIED: delay 50, log tangling ratio vanilla / GRU+MLP, paired by seed")
    out = {}
    for cond in CONDS:
        lr = {}
        for k in FACTORS:
            lr[k] = np.log(seed_level(res[f"x{k}|{cond}|pure_rnn|trained"])) - \
                    np.log(seed_level(res[f"x{k}|{cond}|rnn|trained"]))
        for f in FACTORS[1:]:
            lr[f"sub{f}"] = np.log(seed_level(res[f"x1sub{f}|{cond}|pure_rnn|trained"])) - \
                            np.log(seed_level(res[f"x1sub{f}|{cond}|rnn|trained"]))
        for k in FACTORS[1:]:
            d = lr[k] - lr[1]
            dc = lr[k] - lr[f"sub{k}"]
            p, pc = wilcoxon(lr[k], lr[1]).pvalue, wilcoxon(lr[k], lr[f"sub{k}"]).pvalue
            tag = "PRIMARY " if (cond == "fb50only" and k == 4) else "        "
            print(f"   {tag}{cond:9s} x{k} vs x1: ratio {np.exp(np.median(lr[1])):.2f} -> "
                  f"{np.exp(np.median(lr[k])):.2f}  shrank in {np.sum(d < 0)}/20  p {p:.2g}   "
                  f"| vs processing control x1sub{k} (ratio {np.exp(np.median(lr[f'sub{k}'])):.2f}): "
                  f"shrank {np.sum(dc < 0)}/20 p {pc:.2g}")
            out[f"{cond}|x{k}"] = dict(ratio_x1=float(np.exp(np.median(lr[1]))),
                                       ratio=float(np.exp(np.median(lr[k]))),
                                       ratio_control=float(np.exp(np.median(lr[f"sub{k}"]))),
                                       n_shrank=int(np.sum(d < 0)), p=float(p),
                                       n_shrank_vs_control=int(np.sum(dc < 0)), p_vs_control=float(pc))
    print("\nSECONDARY: cue-only test R2, vanilla - GRU+MLP (paired by seed)")
    for k in FACTORS:
        a, b = r2[f"x{k}|cue|pure_rnn"], r2[f"x{k}|cue|rnn"]
        d = np.array([a[s] - b[s] for s in SEEDS])
        print(f"   x{k}: vanilla {np.median(list(a.values())):.3f}  GRU {np.median(list(b.values())):.3f}  "
              f"gap {np.median(d):+.3f}")
        out[f"cue_r2_gap|x{k}"] = float(np.median(d))
    j = json.load(open(OUT))
    j["tests"] = out
    json.dump(j, OUT.open("w"), indent=1)


def figure(res, r2, m1):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    xs = np.arange(len(FACTORS))
    for col, (cond, archs) in enumerate(CONDS.items()):
        ax = axes[0, col]
        for tag in archs:
            med, lo, hi = [], [], []
            for k in FACTORS:
                t = seed_level(res[f"x{k}|{cond}|{tag}|trained"])
                med.append(np.median(t))
                lo.append(np.percentile(t, 25))
                hi.append(np.percentile(t, 75))
            ax.errorbar(xs, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], color=COL[tag],
                        marker="o", capsize=3, label=LAB[tag])
            ctrl = [np.median(seed_level(res[f"x1sub{f}|{cond}|{tag}|trained"])) for f in FACTORS[1:]]
            ax.plot(xs[1:], ctrl, color=COL[tag], ls=":", lw=1)
        ax.axhline(np.median(m1), color="k", lw=1.2, label="M1")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{FINE['STEP_MS'] * k:.1f} ms\n({89 // k + (k > 1)} steps)" for k in FACTORS])
        ax.set_ylabel("tangling (median Q)")
        ax.set_title(f"{'delay 50 ms' if cond == 'fb50only' else 'cue-only'}: trained "
                     f"(dotted = x1 nets, same subsampling)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax = axes[1, col]
        for tag in archs:
            v = [np.median(list(r2[f"x{k}|{cond}|{tag}"].values())) for k in FACTORS]
            ax.plot(xs, v, color=COL[tag], marker="o", label=LAB[tag])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"x{k}" for k in FACTORS])
        ax.set_xlabel("time step")
        ax.set_ylabel("test R$^2$ (muscles)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2)
    fig.suptitle("Is the gated > vanilla RNN gap a sequence-length effect? Networks retrained at coarser time steps",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"coarse_step.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
