"""
rotation_m1_rgr.py
==================
Focus on the dynamics-fit metrics: R2_skew, R2_full, and RGR = R2_skew / R2_full
(the original "rotation generation ratio"). Compares reach-windowed M1 against
RNN/MLP hidden states at three condition granularities:

  - 4-reach chunks   (analyse_data needs >=3 conditions; chunk=4 -> nj=2)
  - 8-reach chunks
  - per-mouse

For each signal & granularity we report:
  * the MAGNITUDE of R2_full (if ~0, RGR is a ratio of near-zero numbers = unstable
    -> this is the [[m1-kinematics-rotation-no-correlation]] caveat, re-checked on
    reach-windowed M1), and the fraction of fits with R2_full < 0.1.
  * the model<->M1 Pearson/Spearman correlation for R2_skew, R2_full, RGR.

M1 = raw spikes windowed to each reach [reachInit,reachEnd] (150 fps), z-scored.
M1 and models use the SAME reaches (paired by gid).

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_m1_rgr.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data, OUT
from rotation_m1_rebuilt import m1_reach, _zscore

HERE = Path(__file__).parent
EPS = 1e-6
QUANTS = [("r2_skew", "R²_skew"), ("r2_full", "R²_full"), ("rgr", "RGR = skew/full")]


def with_rgr(met):
    """analyse_data dict -> add rgr; guard tiny/neg R²_full."""
    if met is None:
        return None
    sk, fl = met.get("r2_skew", np.nan), met.get("r2_full", np.nan)
    met = dict(met)
    met["rgr"] = sk / fl if (np.isfinite(fl) and fl > EPS) else np.nan
    return met


def metrics_for(dbc):
    try:
        return with_rgr(analyse_data(dbc, TIMES))
    except Exception:
        return None


def corr(rows, a, key):
    xa = np.array([r[a].get(key, np.nan) for r in rows], float)
    yb = np.array([r["m1"].get(key, np.nan) for r in rows], float)
    ok = np.isfinite(xa) & np.isfinite(yb)
    xa, yb = xa[ok], yb[ok]
    if len(xa) < 4:
        return None
    r_p, p_p = pearsonr(xa, yb)
    rho, p_s = spearmanr(xa, yb)
    return dict(n=len(xa), r=r_p, p=p_p, rho=rho, p_s=p_s, x=xa, y=yb)


def magnitudes(rows, sig, tag):
    full = np.array([r[sig]["r2_full"] for r in rows], float)
    skew = np.array([r[sig]["r2_skew"] for r in rows], float)
    rgr = np.array([r[sig]["rgr"] for r in rows], float)
    full = full[np.isfinite(full)]
    frac_low = float(np.mean(full < 0.1)) if len(full) else np.nan
    print(f"    {tag:<5} R²_full mean={np.nanmean(full):.3f} (med {np.nanmedian(full):.3f}, "
          f"frac<0.1={frac_low:.0%})  R²_skew mean={np.nanmean(skew):.3f}  "
          f"RGR mean={np.nanmean(rgr):.3f} (med {np.nanmedian(rgr):.3f})")


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)
    print(f"Loaded RNN + MLP (input={in_sz}, output={out_sz})\n")

    # per-reach trajectories paired by gid
    traj = {}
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
            seq.append({"m1": _zscore(resample(M)), "rnn": rnn_h, "mlp": mlp_h})
        traj[m] = seq
    print("reaches/mouse:", {m: len(traj[m]) for m in traj}, "\n")

    def build(granularity):
        rows = []
        for m, seq in traj.items():
            if granularity == "mouse":
                groups = [seq] if len(seq) >= 3 else []
            else:
                c = granularity
                groups = [seq[j*c:(j+1)*c] for j in range(len(seq)//c)]
            for grp in groups:
                rec = {"mouse": m}
                ok = True
                for sig in ("m1", "rnn", "mlp"):
                    met = metrics_for({i: g[sig] for i, g in enumerate(grp)})
                    if met is None:
                        ok = False; break
                    rec[sig] = met
                if ok:
                    rows.append(rec)
        return rows

    GRAINS = [(4, "4-reach chunks"), (8, "8-reach chunks"), ("mouse", "per-mouse")]
    store = {}
    for g, gname in GRAINS:
        rows = build(g)
        store[gname] = rows
        print(f"========== {gname}  (n={len(rows)}) ==========")
        print("  magnitudes:")
        for sig, tag in (("m1", "M1"), ("rnn", "RNN"), ("mlp", "MLP")):
            magnitudes(rows, sig, tag)
        for arch in ("rnn", "mlp"):
            print(f"  {arch.upper()} ↔ M1 correlation:")
            print(f"    {'quantity':<16} {'n':>4} {'Pearson r':>10} {'p':>8} {'Spearman':>9} {'p':>8}")
            for key, label in QUANTS:
                c = corr(rows, arch, key)
                if c is None:
                    print(f"    {label:<16} {'--':>4}"); continue
                flag = "  *" if c["p"] < 0.05 else ""
                print(f"    {label:<16} {c['n']:>4} {c['r']:>10.2f} {c['p']:>8.3f} "
                      f"{c['rho']:>9.2f} {c['p_s']:>8.3f}{flag}")
        print()

    # ── figure: 3 quantities (rows) x 3 granularities (cols), MLP↔M1 ─────────
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    for ri, (key, label) in enumerate(QUANTS):
        for ci, (_, gname) in enumerate(GRAINS):
            ax = axes[ri, ci]
            c = corr(store[gname], "mlp", key)
            if c is None:
                ax.text(0.5, 0.5, "n/a", ha="center"); ax.set_axis_off(); continue
            big = c["n"] > 20
            ax.scatter(c["x"], c["y"], s=22 if big else 55, alpha=0.6 if big else 0.9,
                       color="#ff7f0e", zorder=3)
            sl, ic = np.polyfit(c["x"], c["y"], 1)
            xs = np.array([c["x"].min(), c["x"].max()])
            ax.plot(xs, sl*xs+ic, color="crimson" if c["p"] < 0.05 else "#999", lw=1.5)
            ax.set_title(f"{label} — {gname} (n={c['n']})\n"
                         f"r={c['r']:.2f} p={c['p']:.3f}  ρ={c['rho']:.2f} p={c['p_s']:.3f}",
                         fontsize=9)
            ax.set_xlabel(f"MLP {label}", fontsize=8)
            ax.set_ylabel(f"M1 {label}", fontsize=8)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(alpha=0.2, ls="--")
    fig.suptitle("MLP hidden vs reach-windowed M1 — R²_skew / R²_full / RGR "
                 "across granularities", fontsize=14)
    plt.tight_layout()
    out = OUT / "rgr_m1_granularity_mlp.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
