"""
capacity_m1_corr.py
===================
Does a better model of the muscle activity look more like M1?

The 20-seed sweep could not answer this -- those networks span only 3-15% in
test MSE, so there was no accuracy axis to regress against, and all 12
accuracy-vs-similarity tests came back null with |r| <= 0.25. arch_capacity.py
builds a real axis (hidden width, and training time); this script puts the M1
correlation on it.

Method matches seed_correlation.py exactly so the numbers are comparable:
matched reaches (the SAME trials for M1 and every network), no per-system
rotationality selection, N_DRAW draws of N_COND reaches, and the per-model
summary is the median over draws.

The question then is a regression across the ladder, per architecture and
metric: does median r vs M1 rise as test MSE falls? A negative correlation
(lower MSE -> higher similarity) is the Yamins/DiCarlo-style prediction.

Outputs:
    traj_capacity.pkl                 hidden states for every ladder model
    capacity_m1_corr.json             per-model r, and the trend tests
    figures_mouse_ephys/report_capacity_m1.png / .svg

Run:  cd scripts/mouse_data && conda run -n myosuite python capacity_m1_corr.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import (                                   # noqa: E402
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_capacity import fresh                             # noqa: E402
from arch_rotation_corr import resample, TIMES              # noqa: E402
from reach_quality import keep_gids                         # noqa: E402
from rotation_metrics import analyse_data                   # noqa: E402

CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear,
       "pure_rnn": MusclePureRNN, "mlp": MuscleMLP}
LABEL = {"rnn": "GRU + MLP head", "gru_linear": "GRU + linear",
         "pure_rnn": "vanilla RNN", "mlp": "feedforward"}
COLOR = {"gru_linear": "#4fa3d1", "rnn": "#1f77b4",
         "pure_rnn": "#8c6bb1", "mlp": "#d1660d"}
# rgr is derived (r2_skew / r2_full) and r2_full is carried explicitly: if the
# accuracy trend in R2_skew is really a fit-quality trend, r2_full will show the
# same trend and RGR -- which divides it out -- will not.
METRICS = [("r2_skew", "R2_skew"), ("rgr", "RGR"), ("r2_full", "R2_full"),
           ("tangling", "Tangling"), ("circ", "Circulation")]
R2_FULL_FLOOR = 0.01   # below this the RGR ratio is two near-zero numbers
N_COND, DRAW_SEED = 8, 0
CACHE = HERE / "traj_capacity.pkl"
OUT = HERE / "capacity_m1_corr.json"

# how often the RGR ratio had to be dropped for an unusable denominator
rgr_dropped = {"m1": 0, "net": 0, "total_m1": 0, "total_net": 0}


def metrics_of(r, which):
    """Metrics from an analyse_data record, plus derived RGR = r2_skew/r2_full.

    RGR is only meaningful when the unconstrained fit is not itself ~0; below
    R2_FULL_FLOOR it is a ratio of two near-zero numbers, so it is dropped and
    counted rather than allowed to produce a huge unstable value.
    """
    out = {k: float(r[k]) for k in ("r2_skew", "r2_full", "tangling", "circ")}
    rf = out["r2_full"]
    usable = np.isfinite(rf) and rf > R2_FULL_FLOOR
    out["rgr"] = out["r2_skew"] / rf if usable else float("nan")
    rgr_dropped[f"total_{which}"] += 1
    if not usable:
        rgr_dropped[which] += 1
    return out


def ladder_models():
    """(key, tag, axis, width, ckpt, val, test) for every ladder checkpoint."""
    cap = json.load(open(HERE / "arch_capacity.json"))["results"]
    out = []
    for axis in ("capacity", "training"):
        for tag, d in cap.get(axis, {}).items():
            for lab, rec in d.items():
                w = rec["width"]
                ck = (HERE / f"arch_cap_{tag}_w{w}.pt" if axis == "capacity"
                      else HERE / f"arch_cap_{tag}_ep{rec['epochs']}.pt")
                if ck.exists():
                    out.append(dict(key=f"{axis}|{tag}|{lab}", tag=tag,
                                    axis=axis, label=lab, width=w, ckpt=ck,
                                    val=rec["val"], test=rec["test"]))
    return out


def build(models):
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    any_r = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_r[0].shape[1], any_r[1].shape[1]

    nets = {}
    for m in models:
        net = fresh(CLS[m["tag"]], m["width"], in_sz, out_sz)
        net.load_state_dict(torch.load(m["ckpt"], map_location=DEVICE,
                                       weights_only=True))
        net.eval()
        nets[m["key"]] = net
    print(f"loaded {len(nets)} ladder models")

    traj = {}
    for mouse, d in by_mouse.items():
        for gid, v in d.items():
            xt = torch.from_numpy(
                scaler.transform(v[0]).astype(np.float32)).unsqueeze(0).to(DEVICE)
            traj.setdefault(mouse, {})[gid] = {
                k: resample(n.hidden_states(xt).cpu().numpy())
                for k, n in nets.items()}
    pickle.dump(traj, CACHE.open("wb"))
    print(f"wrote {CACHE.name}")
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=25)
    a = ap.parse_args()

    models = ladder_models()
    if not models:
        sys.exit("no ladder checkpoints found - run arch_capacity.py first")
    cap = build(models)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in cap.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    mice = sorted(pool, key=int)
    keys = [m["key"] for m in models]
    print(f"{len(mice)} mice, {a.draws} draws of {N_COND} reaches, "
          f"{len(keys)} ladder models\n")

    rng = np.random.default_rng(DRAW_SEED)
    acc = {f"{mk}|{k}": [] for mk, _ in METRICS for k in keys}
    for d in range(a.draws):
        vals = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            r = analyse_data({i: al[m][x]["m1_new"] for i, x in enumerate(take)},
                             TIMES)
            if r is None:
                continue
            rec = {"m1": metrics_of(r, "m1")}
            ok = True
            for k in keys:
                rr = analyse_data({i: cap[m][x][k] for i, x in enumerate(take)},
                                  TIMES)
                if rr is None:
                    ok = False
                    break
                rec[k] = metrics_of(rr, "net")
            if ok:
                vals[m] = rec
        ms = list(vals)
        if len(ms) < 3:
            continue
        for mk, _ in METRICS:
            y = np.array([vals[m]["m1"][mk] for m in ms])
            for k in keys:
                x = np.array([vals[m][k][mk] for m in ms])
                good = np.isfinite(x) & np.isfinite(y)
                if good.sum() >= 3:
                    acc[f"{mk}|{k}"].append(float(pearsonr(x[good], y[good])[0]))
        if (d + 1) % 5 == 0:
            print(f"  draw {d + 1}/{a.draws}")

    print(f"\nRGR denominator unusable (r2_full <= {R2_FULL_FLOOR}): "
          f"M1 {rgr_dropped['m1']}/{rgr_dropped['total_m1']}, "
          f"networks {rgr_dropped['net']}/{rgr_dropped['total_net']}")

    # ---- per-model summary ------------------------------------------------
    info = {m["key"]: m for m in models}
    per_model = {}
    for mk, mlab in METRICS:
        for k in keys:
            v = np.array(acc[f"{mk}|{k}"], float)
            v = v[np.isfinite(v)]
            if v.size:
                per_model[f"{mlab}|{k}"] = {
                    "median_r": float(np.median(v)),
                    "test_mse": info[k]["test"], "val_mse": info[k]["val"],
                    "axis": info[k]["axis"], "tag": info[k]["tag"],
                    "label": info[k]["label"], "width": info[k]["width"]}

    # ---- the trend test ---------------------------------------------------
    trends = {}
    print(f"\n{'='*92}")
    print("DOES M1 SIMILARITY TRACK TASK ACCURACY?")
    print("regression of median r vs M1 on test MSE, across each ladder")
    print("negative r = lower MSE (better model) -> higher M1 similarity")
    print(f"{'='*92}")
    print(f"  {'axis':10s}{'metric':13s}{'architecture':16s}{'n':>3}"
          f"{'MSE range':>12}{'pearson':>10}{'p':>8}{'spearman':>10}{'p':>8}")
    for axis in ("capacity", "training"):
        for mk, mlab in METRICS:
            for tag in CLS:
                pts = [(r["test_mse"], r["median_r"]) for kk, r in per_model.items()
                       if kk.startswith(f"{mlab}|") and r["axis"] == axis
                       and r["tag"] == tag]
                if len(pts) < 4:
                    continue
                x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
                pr, sr = pearsonr(x, y), spearmanr(x, y)
                trends[f"{axis}|{mlab}|{tag}"] = {
                    "n": len(pts), "pearson_r": float(pr[0]), "pearson_p": float(pr[1]),
                    "spearman_r": float(sr.correlation), "spearman_p": float(sr.pvalue),
                    "mse_range": float(x.max() / x.min())}
                star = " *" if pr[1] < 0.05 else ""
                print(f"  {axis:10s}{mlab:13s}{LABEL[tag]:16s}{len(pts):3d}"
                      f"{x.max()/x.min():11.1f}x{pr[0]:+10.3f}{pr[1]:8.3f}"
                      f"{sr.correlation:+10.3f}{sr.pvalue:8.3f}{star}")
        print()

    json.dump({"per_model": per_model, "trends": trends,
               "draws": a.draws}, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")
    make_figure(per_model)


def make_figure(per_model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUTD = HERE / "figures_mouse_ephys"; OUTD.mkdir(exist_ok=True)
    axes_list = ["capacity", "training"]
    fig, axs = plt.subplots(len(axes_list), len(METRICS),
                            figsize=(21.0, 8.0), squeeze=False)
    for i, axis in enumerate(axes_list):
        for j, (mk, mlab) in enumerate(METRICS):
            ax = axs[i][j]
            for tag in CLS:
                pts = sorted(((r["test_mse"], r["median_r"], r["label"])
                              for kk, r in per_model.items()
                              if kk.startswith(f"{mlab}|") and r["axis"] == axis
                              and r["tag"] == tag), key=lambda p: p[0])
                if len(pts) < 2:
                    continue
                x = [p[0] for p in pts]; y = [p[1] for p in pts]
                ax.plot(x, y, "-o", color=COLOR[tag], ms=5, lw=1.5,
                        alpha=.9, label=LABEL[tag] if (i == 0 and j == 0) else None)
            ax.axhline(0, color="#3a4149", lw=1.0)
            ax.set_xscale("log")
            ax.grid(alpha=.22)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(mlab, fontsize=11.5)
            if j == 0:
                ax.set_ylabel(f"{axis} ladder\nmedian r vs M1", fontsize=10)
            if i == len(axes_list) - 1:
                ax.set_xlabel("test MSE  (log; better ->)", fontsize=9.5)
            ax.invert_xaxis()
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=4,
               frameon=False, fontsize=10)
    fig.suptitle("Does a better model of the muscles look more like M1?\n"
                 "each point is one trained network; x inverted so better "
                 "models are to the right", fontsize=13, y=1.01)
    fig.tight_layout()
    for ext in ("png", "svg"):
        p = OUTD / f"report_capacity_m1.{ext}"
        fig.savefig(p, dpi=165 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {p.name}")


if __name__ == "__main__":
    main()
