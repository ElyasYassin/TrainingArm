"""
rotation_m1_granularity.py
==========================
Model (RNN/MLP) hidden-state  <->  reach-windowed M1  rotational-metric
correlation at THREE condition granularities:

  1. per-reach     : each single reach is one data point (geo_metrics:
                     circulation + tangling only; jPCA needs >=3 conditions)
  2. 8-reach chunks: non-overlapping groups of 8 reaches within a mouse, full
                     5 metrics via analyse_data; correlated pooled across chunks
  3. per-mouse     : all of a mouse's reaches pooled -> full 5 metrics; correlated
                     across the 8 mice  (same as rotation_m1_rebuilt.py)

M1 is rebuilt from raw spikes, windowed to each reach's [reachInit,reachEnd]
(150 fps key), z-scored per neuron — i.e. the alignment-corrected rasters from
[[m1-raster-alignment-artifact]]. M1 and the model hidden states use the SAME
reaches (paired by gid), so chunks/points correspond exactly.

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_m1_granularity.py
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES, METRICS
from rotation_metrics import analyse_data, _circulation, _tangling, OUT
from rotation_m1_rebuilt import m1_reach, _zscore   # reach-windowed M1 builder

HERE = Path(__file__).parent
CHUNK = 8


# ── geo metrics for any chunk size (incl. single reach), from corr_sweep ─────
def _zscore_pca(traj_list, k):
    A = np.concatenate(traj_list, 0).astype(float)
    mu, sd = A.mean(0, keepdims=True), A.std(0, keepdims=True) + 1e-8
    An = (A - mu) / sd
    kk = min(k, An.shape[1], An.shape[0] - 1)
    if kk < 2:
        return None
    _, _, Vt = np.linalg.svd(An, full_matrices=False)
    proj = An @ Vt[:kk].T
    lens = [t.shape[0] for t in traj_list]
    ends = np.cumsum(lens); starts = np.concatenate([[0], ends[:-1]])
    return [proj[s:e] for s, e in zip(starts, ends)]


def geo_metrics(traj_list):
    pc2 = _zscore_pca(traj_list, 2)
    circ = _circulation(pc2)[0] if pc2 is not None else np.nan
    pc6 = _zscore_pca(traj_list, 6)
    tang = _tangling(pc6, 0.02) if pc6 is not None else np.nan
    return {"circ": circ, "tangling": tang}


def correlate(rows, a, b, key):
    xa = np.array([r[a].get(key, np.nan) for r in rows], float)
    yb = np.array([r[b].get(key, np.nan) for r in rows], float)
    ok = np.isfinite(xa) & np.isfinite(yb)
    xa, yb = xa[ok], yb[ok]
    if len(xa) < 4:
        return None
    r_p, p_p = pearsonr(xa, yb)
    rho, p_s = spearmanr(xa, yb)
    return dict(n=len(xa), r=r_p, p=p_p, rho=rho, p_s=p_s, x=xa, y=yb)


def report(title, rows, arch, keys):
    print(f"\n=== {title}  (n={len(rows)}) ===")
    print(f"{'metric':<26} {'n':>4} {'Pearson r':>10} {'p':>8} {'Spearman':>9} {'p':>8}")
    res = {}
    for key, label in keys:
        c = correlate(rows, arch, "m1", key)
        res[key] = c
        if c is None:
            print(f"{label:<26} {'--':>4}"); continue
        flag = "  *" if c["p"] < 0.05 else ""
        print(f"{label:<26} {c['n']:>4} {c['r']:>10.2f} {c['p']:>8.3f} "
              f"{c['rho']:>9.2f} {c['p_s']:>8.3f}{flag}")
    return res


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)
    print(f"Loaded RNN + MLP (input={in_sz}, output={out_sz})\n")

    # ── per-reach trajectories (paired by gid), per mouse ────────────────────
    traj = {}   # mouse -> list of (gid, dict(m1=, rnn=, mlp=))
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
            seq.append((gid, {"m1": _zscore(resample(M)), "rnn": rnn_h, "mlp": mlp_h}))
        traj[m] = seq
        print(f"  M{m}: {len(seq)} reaches")

    for arch in ("rnn", "mlp"):
        print(f"\n{'#'*70}\n# {arch.upper()} hidden  vs  reach-windowed M1\n{'#'*70}")

        # 1. per-reach
        pr = []
        for m in traj:
            for gid, d in traj[m]:
                pr.append({"mouse": m,
                           arch: geo_metrics([d[arch]]),
                           "m1":  geo_metrics([d["m1"]])})
        res_pr = report(f"{arch.upper()} per-reach (geo: circ+tangling)", pr, arch,
                        [("circ", "Plane circulation"), ("tangling", "Tangling (maxQ)")])

        # 2. 8-reach chunks
        ch = []
        for m in traj:
            seq = traj[m]
            for j in range(len(seq) // CHUNK):
                grp = seq[j * CHUNK:(j + 1) * CHUNK]
                a_dbc = {i: g[1][arch] for i, g in enumerate(grp)}
                m_dbc = {i: g[1]["m1"]  for i, g in enumerate(grp)}
                try:
                    a_met = analyse_data(a_dbc, TIMES)
                    m_met = analyse_data(m_dbc, TIMES)
                except Exception:
                    continue
                if a_met is None or m_met is None:
                    continue
                ch.append({"mouse": m, arch: a_met, "m1": m_met})
        res_ch = report(f"{arch.upper()} 8-reach chunks (full 5 metrics)", ch, arch, METRICS)

        # 3. per-mouse
        pm = []
        for m in traj:
            seq = traj[m]
            if len(seq) < 3:
                continue
            a_dbc = {i: g[1][arch] for i, g in enumerate(seq)}
            m_dbc = {i: g[1]["m1"]  for i, g in enumerate(seq)}
            try:
                a_met = analyse_data(a_dbc, TIMES)
                m_met = analyse_data(m_dbc, TIMES)
            except Exception:
                continue
            if a_met is None or m_met is None:
                continue
            pm.append({"mouse": m, arch: a_met, "m1": m_met})
        res_pm = report(f"{arch.upper()} per-mouse (full 5 metrics)", pm, arch, METRICS)

        # ── figure: circulation across the 3 granularities ──────────────────
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        for ax, (res, tag) in zip(axes, [(res_pr, "per-reach"),
                                         (res_ch, f"{CHUNK}-reach chunks"),
                                         (res_pm, "per-mouse")]):
            c = res.get("circ")
            if c is None:
                ax.text(0.5, 0.5, "n/a", ha="center"); continue
            ax.scatter(c["x"], c["y"], s=24 if c["n"] > 30 else 55,
                       alpha=0.6 if c["n"] > 30 else 0.9, color="#3182bd", zorder=3)
            sl, ic = np.polyfit(c["x"], c["y"], 1)
            xs = np.array([c["x"].min(), c["x"].max()])
            ax.plot(xs, sl * xs + ic, color="crimson" if c["p"] < 0.05 else "#999", lw=1.5)
            ax.set_title(f"{tag}  (n={c['n']})\nr={c['r']:.2f} p={c['p']:.3f}  "
                         f"ρ={c['rho']:.2f} p={c['p_s']:.3f}", fontsize=10)
            ax.set_xlabel(f"{arch.upper()} hidden circulation", fontsize=9)
            ax.set_ylabel("reach-windowed M1 circulation", fontsize=9)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(alpha=0.2, ls="--")
        fig.suptitle(f"{arch.upper()} hidden vs reach-windowed M1 — plane circulation "
                     f"across granularities", fontsize=13)
        plt.tight_layout()
        out = OUT / f"granularity_{arch}_m1_circ.png"
        plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
