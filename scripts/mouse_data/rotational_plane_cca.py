"""
rotational_plane_cca.py
=======================
Rotational-plane CCA: does the RNN or MLP rotate in a subspace that aligns with
M1's rotation plane? More targeted than full-population SVCCA, which dilutes the
2-D rotation plane among ~20 PCs.

Per mouse, over the SAME reach-matched conditions:
  1. fit jPCA separately for M1 / RNN / MLP, take the top rotational plane (jPC1-2).
  2. canonical correlation between each model's plane trajectories and M1's, stacked
     over matched conditions -> mean canonical correlation.
  3. condition-shuffle null (arch_cca.svcca_with_null) to subtract the shared
     reach-shape component; report obs - null.
Paired RNN-M1 vs MLP-M1 across the 8 mice + a figure panel.

Run:  cd scripts/mouse_data && conda run -n myosuite python rotational_plane_cca.py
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
import jPCA

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import _snap, NUM_JPCS, TSTART, TEND, OUT
from rotation_m1_rebuilt import m1_reach, _zscore
from arch_cca import svcca_with_null

HERE = Path(__file__).parent
C_RNN, C_MLP = "#1f77b4", "#ff7f0e"
K_PLANE = 2                                   # jPC1-2 rotational plane


def plane_stack(dbc, times, k=K_PLANE):
    """Fit jPCA over a fixed condition set; return (stacked (n_cond*T, k), n_cond, T)."""
    sel = [dbc[i] for i in sorted(dbc)]
    D = sel[0].shape[1]
    nj = (min(NUM_JPCS, D, len(sel) - 1) // 2) * 2
    if nj < 2:
        return None
    tl = list(times); ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    try:
        m = jPCA.JPCA(num_jpcs=nj)
        proj, _, _, _ = m.fit(sel, times=tl, tstart=ts, tend=te)
    except Exception as e:
        print(f"    jPCA failed: {e}"); return None
    P = [p[:, :k] for p in proj]
    T = P[0].shape[0]
    return np.vstack(P), len(P), T


def compute():
    cache = HERE / "plane_cca.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    scaler = pickle.load(open(HERE / "arch_scaler.pkl", "rb"))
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
            seq.append({"rnn": rnn_h, "mlp": mlp_h, "m1_new": _zscore(resample(M))})
        if len(seq) < 3:
            continue
        planes = {}
        for k in ("m1_new", "rnn", "mlp"):
            ps = plane_stack({i: d[k] for i, d in enumerate(seq)}, TIMES)
            if ps is None:
                break
            planes[k] = ps
        if len(planes) < 3:
            continue
        Xm1, ncond, T = planes["m1_new"]
        svc = {}
        for arch in ("rnn", "mlp"):
            Xa = planes[arch][0]
            s = svcca_with_null(Xa, Xm1, ncond, T, n_perm=200)
            svc[arch] = s["obs"] - s["null_mean"]
            svc[f"{arch}_obs"] = s["obs"]; svc[f"{arch}_p"] = s["p"]
        rows.append(dict(mouse=m, svc=svc))
        print(f"  M{m}: ncond={ncond} T={T}  plane-CCA obs-null  "
              f"RNN={svc['rnn']:+.3f}(p{svc['rnn_p']:.2f})  MLP={svc['mlp']:+.3f}(p{svc['mlp_p']:.2f})")
    pickle.dump(rows, cache.open("wb"))
    return rows


def figure(rows):
    mids = [r["mouse"] for r in rows]
    rnn = np.array([r["svc"]["rnn"] for r in rows])
    mlp = np.array([r["svc"]["mlp"] for r in rows])
    p = wilcoxon(rnn, mlp).pvalue
    se = lambda a: np.std(a) / np.sqrt(len(a))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[2, 1]))
    x = np.arange(len(rows)); w = 0.38
    ax1.bar(x - w/2, rnn, w, color=C_RNN, label="RNN")
    ax1.bar(x + w/2, mlp, w, color=C_MLP, label="MLP")
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels([f"M{m}" for m in mids], fontsize=9)
    ax1.set_ylabel("plane-CCA to M1\n(obs − shuffle null)", fontsize=10)
    ax1.set_title("Rotational-plane CCA to corrected M1 (jPC1–2), per mouse", fontsize=12, loc="left")
    ax1.legend(frameon=False, ncol=2, fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False); ax1.grid(axis="y", alpha=0.2, ls="--")

    for a, b in zip(rnn, mlp):
        ax2.plot([0, 1], [a, b], color="0.75", lw=0.8, zorder=1)
    ax2.scatter(np.zeros(len(rnn)), rnn, color=C_RNN, s=42, zorder=3)
    ax2.scatter(np.ones(len(mlp)), mlp, color=C_MLP, s=42, zorder=3)
    ax2.errorbar([0, 1], [rnn.mean(), mlp.mean()], yerr=[se(rnn), se(mlp)],
                 fmt="s", color="black", ms=9, capsize=5, zorder=4)
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_xlim(-0.4, 1.4); ax2.set_xticks([0, 1]); ax2.set_xticklabels(["RNN", "MLP"])
    ax2.set_ylabel("plane-CCA (obs − null)", fontsize=10)
    ax2.set_title(f"Paired  (Wilcoxon p={p:.3f})", fontsize=12, loc="left")
    ax2.spines[["top", "right"]].set_visible(False); ax2.grid(axis="y", alpha=0.2, ls="--")

    plt.tight_layout()
    for ext in ("png", "svg"):
        out = OUT / f"paper_plane_cca.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight"); print(f"Saved {out}")
    plt.close(fig)

    print(f"\nplane-CCA obs-null:  RNN {rnn.mean():+.3f}±{se(rnn):.3f}   "
          f"MLP {mlp.mean():+.3f}±{se(mlp):.3f}   paired Wilcoxon p={p:.3f}")
    mw = int(np.sum(mlp > rnn))
    print(f"MLP more plane-aligned than RNN in {mw}/{len(rows)} mice")


if __name__ == "__main__":
    figure(compute())
