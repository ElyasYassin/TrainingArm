"""
metric_correlation_report.py
============================
Systematic RNN/MLP/M1 cross-correlation of rotation metrics under several
data-point definitions, for a report.

Metrics (that make sense to correlate):
    Complex-eig, Antisymmetry, R2_skew, Tangling, Circulation.
Pairs (3 per metric):  MLP-M1, RNN-M1, RNN-MLP.

Data-point schemes:
    all8         : one point per mouse, all 8 mice (cached values).
    no_outlier   : per-mouse, M271 dropped (n=7).
    extremes     : per-mouse, the 2 lowest + 2 highest M1 mice for that metric (n=4).
    chunks       : metric computed on non-overlapping groups of K reaches -> many
                   points, coloured by mouse (recomputed from trajectories).

Outputs one figure per scheme (metrics x 3 pairs) into figures_mouse_ephys/report_*
and a JSON summary (report_summary.json) of every r / p / rho / n.

Run:  cd scripts/mouse_data && conda run -n myosuite python metric_correlation_report.py
"""
from __future__ import annotations
import json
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
from rotation_metrics import analyse_data
from rotation_m1_rebuilt import m1_reach, _zscore

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)
C_MLP, C_RNN, C_GREEN = "#ff7f0e", "#1f77b4", "#2ca02c"
CHUNK_K = 10

METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
PAIRS = [("mlp", "m1_new", "MLP", "M1", C_MLP),
         ("rnn", "m1_new", "RNN", "M1", C_RNN),
         ("rnn", "mlp", "RNN", "MLP", C_GREEN)]


# ── trajectory cache (needed only for the chunk scheme) ──────────────────────
def build_traj():
    cache = HERE / "traj_by_mouse.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    scaler = pickle.load(open(HERE / "arch_scaler.pkl", "rb"))
    models = load_models(in_sz, out_sz)
    traj = {}
    for m in sorted(by_mouse, key=int):
        d = {}
        for gid in sorted(by_mouse[m]):
            M = m1_reach(m, gid)
            if M is None:
                continue
            X = by_mouse[m][gid][0]
            xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            d[gid] = {"rnn": rnn_h, "mlp": mlp_h, "m1_new": _zscore(resample(M))}
        if len(d) >= 3:
            traj[m] = d
        print(f"  traj M{m}: {len(d)} reaches")
    pickle.dump(traj, cache.open("wb"))
    return traj


def chunk_points():
    cache = HERE / "chunk_metrics.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    traj = build_traj()
    pts = []
    for m, d in traj.items():
        gids = sorted(d)
        for c in range(len(gids) // CHUNK_K):
            chunk = gids[c*CHUNK_K:(c+1)*CHUNK_K]
            rec = {"mouse": m, "vals": {}}
            ok = True
            for sysk in ("m1_new", "rnn", "mlp"):
                r = analyse_data({i: d[g][sysk] for i, g in enumerate(chunk)}, TIMES)
                if r is None:
                    ok = False; break
                for mk, _ in METRICS:
                    rec["vals"].setdefault(mk, {})[sysk] = r[mk]
            if ok:
                pts.append(rec)
        print(f"  chunks M{m}: {len(gids)//CHUNK_K} of {CHUNK_K}")
    pickle.dump(pts, cache.open("wb"))
    return pts


# ── correlation panel ────────────────────────────────────────────────────────
def panel(ax, pts, mkey, xk, yk, xlab, ylab, color, colour_by_mouse=False):
    x = np.array([p["vals"][mkey][xk] for p in pts], float)
    y = np.array([p["vals"][mkey][yk] for p in pts], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        ax.text(0.5, 0.5, "n<3", ha="center"); ax.set_axis_off(); return None
    if colour_by_mouse:
        mice = sorted({p["mouse"] for p in pts}, key=int)
        cm = {mm: plt.cm.tab10(i % 10) for i, mm in enumerate(mice)}
        cols = [cm[p["mouse"]] for p, o in zip(pts, ok) if o]
        ax.scatter(x, y, c=cols, s=22, alpha=0.8, zorder=3)
    else:
        ax.scatter(x, y, s=48, color=color, edgecolor="white", linewidth=0.6, zorder=3)
    r, p = pearsonr(x, y); rho, ps = spearmanr(x, y)
    sl, ic = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()])
    ax.plot(xs, sl*xs+ic, color=color if p < 0.05 else "0.6", lw=1.6, zorder=2)
    ax.set_xlabel(f"{xlab}", fontsize=8); ax.set_ylabel(f"{ylab}", fontsize=8)
    ax.set_title(f"{xlab}v{ylab}: r={r:+.2f} p={p:.3f} | ρ={rho:+.2f} n={len(x)}", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    return dict(r=r, p=p, rho=rho, p_rho=ps, n=int(len(x)))


def scheme_points(scheme, rows, mkey=None):
    if scheme == "all8":
        return rows
    if scheme == "no_outlier":
        return [r for r in rows if r["mouse"] != "271"]
    if scheme == "extremes":
        vals = [(r, r["vals"][mkey]["m1_new"]) for r in rows if np.isfinite(r["vals"][mkey]["m1_new"])]
        vals.sort(key=lambda t: t[1])
        return [t[0] for t in vals[:2] + vals[-2:]]
    raise ValueError(scheme)


def make_scheme_figure(scheme, rows, chunk_pts, summary):
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(12, 3.0 * len(METRICS)))
    for i, (mkey, mlab) in enumerate(METRICS):
        pts = chunk_pts if scheme == "chunks" else scheme_points(scheme, rows, mkey)
        for j, (xk, yk, xlab, ylab, color) in enumerate(PAIRS):
            res = panel(axes[i, j], pts, mkey, xk, yk, xlab, ylab, color,
                        colour_by_mouse=(scheme == "chunks"))
            if res:
                summary.append(dict(scheme=scheme, metric=mlab, pair=f"{xlab}-{ylab}", **res))
        axes[i, 0].set_ylabel(f"{mlab}\n(y = M1)", fontsize=9)
    n_desc = {"all8": "one point per mouse (n=8)",
              "no_outlier": "per mouse, M271 dropped (n=7)",
              "extremes": "per mouse, 2 lowest + 2 highest M1 (n=4)",
              "chunks": f"groups of {CHUNK_K} reaches, coloured by mouse"}[scheme]
    fig.suptitle(f"Rotation-metric correlations — {scheme}: {n_desc}", fontsize=13, y=1.0)
    plt.tight_layout()
    for ext in ("png", "svg"):
        out = OUT / f"report_{scheme}.{ext}"
        plt.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report_{scheme}.png/.svg")


def main():
    rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
    chunk_pts = chunk_points()
    summary = []
    for scheme in ("all8", "no_outlier", "extremes", "chunks"):
        make_scheme_figure(scheme, rows, chunk_pts, summary)
    json.dump(summary, open(HERE / "report_summary.json", "w"), indent=1)
    print(f"\nWrote report_summary.json ({len(summary)} rows)")
    # quick text digest of the M1 pairs
    print(f"\n{'scheme':<11}{'metric':<13}{'pair':<9}{'r':>7}{'p':>8}{'rho':>7}{'n':>5}")
    for s in summary:
        if s["pair"] in ("MLP-M1", "RNN-M1"):
            print(f"{s['scheme']:<11}{s['metric']:<13}{s['pair']:<9}"
                  f"{s['r']:>7.2f}{s['p']:>8.3f}{s['rho']:>7.2f}{s['n']:>5}")


if __name__ == "__main__":
    main()
