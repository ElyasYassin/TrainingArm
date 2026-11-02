"""
input_dominance.py
==================
Why do untrained networks score HIGHER than trained ones on R2_skew / Complex-eig
/ Antisymmetry (and closer to M1)?

Hypothesis (user, 2026-10-01): trained networks are dominated by their sensory
input -- the joint kinematics -- which is smooth and low-rotation, so they score
low; random weights add structure of their own, so untrained networks score
higher. Two measurable consequences, per reach, for every system:

  input R2    how much of the system's top-6-PC trajectory is a moment-to-moment
              linear function of the kinematics (top-6 PCs of the 18-dim input,
              + intercept, same reach, same 50 steps). High = input-dominated.
  PR          participation ratio of the z-scored trajectory -- effective
              dimensionality. High = noise-like / spread over many dimensions.

If the hypothesis holds: input R2 trained > untrained, and the rotation metrics
rise as input R2 falls / PR rises, across systems AND across reaches within a
system. M1 and spike-shuffled M1 are included as the noise end of the scale.

Outputs:
    input_dominance.json
    figures_mouse_ephys/input_dominance.{png,svg}

Run:  cd scripts/mouse_data && conda run -n myosuite python input_dominance.py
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
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import reach_metrics                            # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from arch_common import load_reaches_by_mouse, neural_mice, DEVICE     # noqa: E402
from fixed_m1_compare import (ARCHS, UNTRAINED, SEEDS, zs, m1_counts,   # noqa: E402
                              shuffle_counts, counts_to_rates)
from m1_link_common import OUT as FIGDIR                               # noqa: E402

SHOW = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"), ("antisym", "Antisymmetry")]
K = 6
SEED_SUB = SEEDS[:5]                     # 5 seeds per architecture is plenty here
OUT = HERE / "input_dominance.json"


def pcs(A, k=K):
    Z = zs(A)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:k].T


def input_r2(A, kin_pcs):
    Y = pcs(A)
    X = np.column_stack([kin_pcs, np.ones(len(kin_pcs))])
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return 1 - float(np.sum((Y - X @ B) ** 2) / np.sum((Y - Y.mean(0)) ** 2))


def part_ratio(A):
    ev = np.linalg.svd(zs(A), compute_uv=False) ** 2
    return float(ev.sum() ** 2 / np.sum(ev ** 2))


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in by_mouse[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}

    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    any_r = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_r[0].shape[1], any_r[1].shape[1]
    nets = {}
    for tag, cls, lab, _ in ARCHS:
        for s in SEED_SUB:
            torch.manual_seed(s)
            np.random.seed(s)
            u = cls(in_sz, out_sz).to(DEVICE).eval()
            if tag in UNTRAINED:
                nets[f"untrained|{tag}"] = nets.get(f"untrained|{tag}", []) + [u]
            t = cls(in_sz, out_sz).to(DEVICE)
            t.load_state_dict(torch.load(HERE / f"arch_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            nets[f"trained|{tag}"] = nets.get(f"trained|{tag}", []) + [t.eval()]

    rows = {}                                    # system -> list of per-reach dicts

    def add(sysk, A, kp):
        v = reach_metrics(A)
        rows.setdefault(sysk, []).append({"r2_in": input_r2(A, kp), "pr": part_ratio(A),
                                          **{mk: v[mk] for mk, _ in SHOW}})

    for m in mice:
        Cs = m1_counts(m, gids[m])
        for g, C in zip(gids[m], Cs):
            kin = np.asarray(wk[m][g]["kin"], float)
            kp = pcs(kin)
            add("kin", kin, kp)
            add("m1", zs(counts_to_rates(C)), kp)
            add("m1_shuffled", zs(counts_to_rates(shuffle_counts(C))), kp)
            xt = torch.from_numpy(scaler.transform(by_mouse[m][g][0])
                                  .astype(np.float32)).unsqueeze(0).to(DEVICE)
            for k, ns in nets.items():
                vs = [reach_metrics_and(n, xt, kp) for n in ns]
                rows.setdefault(k, []).append({kk: float(np.nanmedian([v[kk] for v in vs]))
                                               for kk in vs[0]})
        print(f"   M{m}: {len(gids[m])} reaches")

    order = ["kin", "trained|pure_rnn", "trained|gru_linear", "trained|rnn", "trained|mlp",
             "untrained|pure_rnn", "untrained|mlp", "untrained|rnn", "m1", "m1_shuffled"]
    res = {"systems": {}, "within": {}}
    print(f"\n{'system':22s}{'input R2':>10}{'PR':>8}" + "".join(f"{l:>14s}" for _, l in SHOW))
    for s in order:
        d = {k: float(np.nanmedian([r[k] for r in rows[s]])) for k in rows[s][0]}
        res["systems"][s] = d
        print(f"{s:22s}{d['r2_in']:>10.3f}{d['pr']:>8.2f}"
              + "".join(f"{d[mk]:>14.3f}" for mk, _ in SHOW))

    # across systems: does rotation track input dominance / dimensionality?
    print("\nACROSS SYSTEMS (n=10 medians), Spearman")
    for mk, lab in SHOW:
        a = [res["systems"][s][mk] for s in order]
        r1 = spearmanr(a, [res["systems"][s]["r2_in"] for s in order])
        r2 = spearmanr(a, [res["systems"][s]["pr"] for s in order])
        res["within"][f"across|{mk}"] = {"rho_r2in": r1.correlation, "rho_pr": r2.correlation}
        print(f"   {lab:13s} vs input R2 rho {r1.correlation:+.2f} (p {r1.pvalue:.3f})"
              f"   vs PR rho {r2.correlation:+.2f} (p {r2.pvalue:.3f})")
    # within each system, across reaches
    print("\nWITHIN SYSTEM, across 203 reaches: Spearman of metric with input R2 | with PR")
    for s in order:
        cells = []
        for mk, lab in SHOW:
            x = np.array([r[mk] for r in rows[s]])
            a = np.array([r["r2_in"] for r in rows[s]])
            b = np.array([r["pr"] for r in rows[s]])
            ok = np.isfinite(x)
            ra = spearmanr(x[ok], a[ok]).correlation
            rb = spearmanr(x[ok], b[ok]).correlation
            res["within"][f"{s}|{mk}"] = {"rho_r2in": ra, "rho_pr": rb}
            cells.append(f"{lab} {ra:+.2f} | {rb:+.2f}")
        print(f"   {s:22s} " + "   ".join(cells))
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")
    figure(res, rows, order)


def reach_metrics_and(n, xt, kp):
    A = resample(n.hidden_states(xt).cpu().numpy())
    v = reach_metrics(A)
    return {"r2_in": input_r2(A, kp), "pr": part_ratio(A), **{mk: v[mk] for mk, _ in SHOW}}


COL = {"kin": "#9a9a9a", "m1": "#111111", "m1_shuffled": "#e0a3b8",
       "trained|rnn": "#2b8cbe", "trained|gru_linear": "#4fa3d1",
       "trained|pure_rnn": "#8c6bb1", "trained|mlp": "#d1660d",
       "untrained|rnn": "#2b8cbe", "untrained|pure_rnn": "#8c6bb1", "untrained|mlp": "#d1660d"}


def figure(res, rows, order):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for i, (mk, lab) in enumerate(SHOW):
        for r, xk, xlab in [(0, "r2_in", "input R² (kinematics → system, same reach)"),
                            (1, "pr", "participation ratio (effective dimensionality)")]:
            ax = axes[r, i]
            for s in order:
                x = np.array([q[xk] for q in rows[s]])
                y = np.array([q[mk] for q in rows[s]])
                face = "white" if s.startswith("untrained") else COL[s]
                ax.scatter(x, y, s=5, color=COL[s], alpha=.15, lw=0)
                d = res["systems"][s]
                ax.scatter(d[xk], d[mk], s=90, color=face, edgecolor=COL[s], lw=2, zorder=4,
                           label=s.replace("|", " "))
            ax.set_xlabel(xlab, fontsize=9)
            ax.set_ylabel(lab, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2, ls="--")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("Is a high rotation score just 'less input-driven / more noise-like'?\n"
                 "big markers = system median (open = untrained) · small = single reaches · "
                 "M1 and spike-shuffled M1 included", fontsize=11.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"input_dominance.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Saved input_dominance.png/.svg")


if __name__ == "__main__":
    main()
