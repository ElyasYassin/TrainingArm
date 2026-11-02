"""
paper_m1_comparison.py
======================
Paper figure: is the RNN or the MLP hidden state more like real M1?

Uses the mouse_data kinematics->muscle regressors (arch_rnn.pt / arch_mlp.pt) and
the alignment-corrected, reach-windowed M1 (raw spikes -> [reachInit,reachEnd],
150 fps, z-scored). Two complementary measures, per mouse (reaches = conditions):

  A/B. SVCCA representational similarity to M1 (obs - condition-shuffle null),
       RNN vs MLP, paired across the 8 mice  -> the "correlation with M1".
  C/D. Rotation-metric LEVELS (circulation, R2_skew) for M1 / RNN / MLP -> which
       architecture's rotational quality matches M1.

Produces figures_mouse_ephys/paper_m1_rnn_vs_mlp.png and prints caption stats.

Run in the myosuite env:
    cd scripts/mouse_data && python paper_m1_comparison.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data, OUT
from rotation_m1_rebuilt import m1_reach, _zscore
from arch_cca import svcca_with_null, T_FIXED

HERE = Path(__file__).parent
C_RNN, C_MLP, C_M1 = "#1f77b4", "#ff7f0e", "#444444"


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    rows = []
    for m in sorted(by_mouse, key=int):
        seq = []
        for gid in sorted(by_mouse[m]):
            M = m1_reach(m, gid)
            if M is None:
                continue
            X = by_mouse[m][gid][0]
            xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            seq.append({"rnn": rnn_h, "mlp": mlp_h, "m1": _zscore(resample(M))})
        if len(seq) < 3:
            continue
        nrch = len(seq)
        m1_stack = np.vstack([d["m1"] for d in seq])
        rnn_stack = np.vstack([d["rnn"] for d in seq])
        mlp_stack = np.vstack([d["mlp"] for d in seq])
        svc_rnn = svcca_with_null(rnn_stack, m1_stack, nrch, T_FIXED, n_perm=200)
        svc_mlp = svcca_with_null(mlp_stack, m1_stack, nrch, T_FIXED, n_perm=200)
        rot = {k: analyse_data({i: d[k] for i, d in enumerate(seq)}, TIMES)
               for k in ("m1", "rnn", "mlp")}
        rows.append(dict(mouse=m, n=nrch,
                         svc_rnn=svc_rnn["obs"] - svc_rnn["null_mean"], p_rnn=svc_rnn["p"],
                         svc_mlp=svc_mlp["obs"] - svc_mlp["null_mean"], p_mlp=svc_mlp["p"],
                         rot=rot))
        print(f"  M{m}: n={nrch}  SVCCA-RNN={rows[-1]['svc_rnn']:+.3f}(p{svc_rnn['p']:.2f})  "
              f"SVCCA-MLP={rows[-1]['svc_mlp']:+.3f}(p{svc_mlp['p']:.2f})")

    mids = [r["mouse"] for r in rows]
    svc_rnn = np.array([r["svc_rnn"] for r in rows])
    svc_mlp = np.array([r["svc_mlp"] for r in rows])

    def levels(metric):
        return {k: np.array([r["rot"][k][metric] if r["rot"][k] else np.nan for r in rows], float)
                for k in ("m1", "rnn", "mlp")}
    circ, skew = levels("circ"), levels("r2_skew")

    # ── paired stats ──────────────────────────────────────────────────────────
    def wpair(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3 or np.allclose(a[ok], b[ok]):
            return np.nan
        return wilcoxon(a[ok], b[ok]).pvalue

    print("\n===== CAPTION STATS =====")
    print(f"SVCCA obs-null: RNN {np.mean(svc_rnn):+.3f}±{np.std(svc_rnn)/np.sqrt(len(svc_rnn)):.3f}  "
          f"MLP {np.mean(svc_mlp):+.3f}±{np.std(svc_mlp)/np.sqrt(len(svc_mlp)):.3f}  "
          f"(paired Wilcoxon p={wpair(svc_rnn, svc_mlp):.3f})")
    for name, L in (("circulation", circ), ("R²_skew", skew)):
        dr = np.abs(L["rnn"] - L["m1"]); dm = np.abs(L["mlp"] - L["m1"])
        print(f"{name} level — M1 {np.nanmean(L['m1']):.3f}  RNN {np.nanmean(L['rnn']):.3f}  "
              f"MLP {np.nanmean(L['mlp']):.3f} | |RNN-M1| vs |MLP-M1| Wilcoxon p={wpair(dr, dm):.3f}")

    # ── figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    x = np.arange(len(mids)); w = 0.38

    # A: per-mouse SVCCA obs-null
    a = ax[0, 0]
    a.bar(x - w/2, svc_rnn, w, color=C_RNN, label="RNN")
    a.bar(x + w/2, svc_mlp, w, color=C_MLP, label="MLP")
    a.axhline(0, color="gray", lw=0.8)
    a.set_xticks(x); a.set_xticklabels([f"M{m}" for m in mids], fontsize=9)
    a.set_ylabel("SVCCA to M1 (obs − null)")
    a.set_title("A. Representational similarity to M1, per mouse", fontsize=11, loc="left")
    a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", alpha=0.2, ls="--")

    # B: paired summary
    b = ax[0, 1]
    for sr, sm in zip(svc_rnn, svc_mlp):
        b.plot([0, 1], [sr, sm], color="0.7", lw=0.9, zorder=1)
    b.scatter(np.zeros(len(svc_rnn)), svc_rnn, color=C_RNN, s=45, zorder=3)
    b.scatter(np.ones(len(svc_mlp)), svc_mlp, color=C_MLP, s=45, zorder=3)
    b.errorbar([0, 1], [np.mean(svc_rnn), np.mean(svc_mlp)],
               yerr=[np.std(svc_rnn)/np.sqrt(len(svc_rnn)), np.std(svc_mlp)/np.sqrt(len(svc_mlp))],
               fmt="s", color="black", ms=9, capsize=5, zorder=4)
    b.axhline(0, color="gray", lw=0.8)
    b.set_xticks([0, 1]); b.set_xticklabels(["RNN", "MLP"])
    b.set_ylabel("SVCCA to M1 (obs − null)")
    b.set_title(f"B. Paired RNN vs MLP (Wilcoxon p={wpair(svc_rnn, svc_mlp):.3f})",
                fontsize=11, loc="left")
    b.spines[["top", "right"]].set_visible(False); b.grid(axis="y", alpha=0.2, ls="--")

    # C/D: rotation levels
    for ax_, L, name, panel in ((ax[1, 0], circ, "Plane circulation", "C"),
                                (ax[1, 1], skew, "R²_skew", "D")):
        means = [np.nanmean(L[k]) for k in ("m1", "rnn", "mlp")]
        sems = [np.nanstd(L[k])/np.sqrt(np.sum(np.isfinite(L[k]))) for k in ("m1", "rnn", "mlp")]
        ax_.bar([0, 1, 2], means, yerr=sems, capsize=5,
                color=[C_M1, C_RNN, C_MLP], zorder=3)
        for xi, k in zip([0, 1, 2], ("m1", "rnn", "mlp")):
            ax_.scatter(np.full(np.sum(np.isfinite(L[k])), xi) + np.random.uniform(-0.08, 0.08, np.sum(np.isfinite(L[k]))),
                        L[k][np.isfinite(L[k])], color="white", edgecolor="0.3", s=22, zorder=4)
        ax_.set_xticks([0, 1, 2]); ax_.set_xticklabels(["M1", "RNN", "MLP"])
        ax_.set_ylabel(name)
        ax_.set_title(f"{panel}. {name} level (mean±SEM, dots=mice)", fontsize=11, loc="left")
        ax_.spines[["top", "right"]].set_visible(False); ax_.grid(axis="y", alpha=0.2, ls="--")

    fig.suptitle("RNN vs MLP hidden-state correspondence to real M1 "
                 "(reach-windowed, n=8 mice)", fontsize=13)
    plt.tight_layout()
    out = OUT / "paper_m1_rnn_vs_mlp.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
