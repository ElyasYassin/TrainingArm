"""
arch_rotation_corr.py
=====================
Architecture <-> kinematics rotational-dynamics comparison, the direct analog of
rotation_metrics_corr.py (which compared real M1 vs kinematics).

For each of the 8 sim mice and each architecture (RNN, MLP):
  - run every reach of that mouse through the trained model
  - extract the hidden-layer population activity (RNN: last-layer GRU hidden;
    MLP: 2nd hidden layer), resample to T=50, use reaches as jPCA conditions
  - compute the 5 rotation metrics on the hidden activity  (rotation_metrics.py)
  - compute the same 5 metrics on that mouse's kinematics (angles+speeds)

Then, per metric, correlate hidden-state value vs kinematics value across mice
(Pearson + Spearman). One scatter panel per metric, one figure per architecture,
plus a printed summary table.

Run in the myosuite env (after arch_train.py):
    cd scripts/mouse_data && python arch_rotation_corr.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import (
    MuscleMLP, MuscleRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from rotation_metrics import analyse_data, OUT

HERE     = Path(__file__).parent
T_FIXED  = 50
MIN_REACHES = 3                      # analyse_data needs >=3 conditions
TIMES    = np.linspace(-0.3, 0.3, T_FIXED)

METRICS = [
    ("r2_skew",  "R²_skew"),
    ("antisym",  "Antisymmetry"),
    ("eigscore", "Complex-eig rotationality"),
    ("tangling", "Tangling (maxQ)"),
    ("circ",     "Plane circulation"),
]


def resample(arr, T=T_FIXED):
    arr = np.asarray(arr, float)
    if len(arr) == T:
        return arr
    xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, T)
    return np.column_stack([interp1d(xo, arr[:, d])(xn) for d in range(arr.shape[1])])


def load_models(input_size, output_size):
    rnn = MuscleRNN(input_size, output_size).to(DEVICE)
    rnn.load_state_dict(torch.load(HERE / "arch_rnn.pt", map_location=DEVICE, weights_only=True))
    rnn.eval()
    mlp = MuscleMLP(input_size, output_size).to(DEVICE)
    mlp.load_state_dict(torch.load(HERE / "arch_mlp.pt", map_location=DEVICE, weights_only=True))
    mlp.eval()
    return {"rnn": rnn, "mlp": mlp}


def mouse_metrics(reaches, scaler, models):
    """
    reaches: {gid: (X, y, kin)}. Returns dict:
        {"rnn": metrics, "mlp": metrics, "kin": metrics} or None if too few reaches.
    Each *_hidden dbc and the kinematics dbc are analysed with the same
    best-8 / jPCA / 5-metric pipeline (rotation_metrics.analyse_data).
    """
    if len(reaches) < MIN_REACHES:
        return None

    rnn_dbc, mlp_dbc, kin_dbc = {}, {}, {}
    for ci, (gid, (X, y, kin)) in enumerate(sorted(reaches.items())):
        x_scaled = scaler.transform(X).astype(np.float32)
        xt = torch.from_numpy(x_scaled).unsqueeze(0).to(DEVICE)
        rnn_h = models["rnn"].hidden_states(xt).cpu().numpy()
        mlp_h = models["mlp"].hidden_states(xt).cpu().numpy()
        rnn_dbc[ci] = resample(rnn_h)
        mlp_dbc[ci] = resample(mlp_h)
        kin_dbc[ci] = resample(kin)

    return {
        "rnn": analyse_data(rnn_dbc, TIMES),
        "mlp": analyse_data(mlp_dbc, TIMES),
        "kin": analyse_data(kin_dbc, TIMES),
    }


def scatter_figure(rows, arch, fname):
    """rows: list of {"mouse", arch: metrics, "kin": metrics}. One panel/metric."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    summary = []
    for ax, (key, label) in zip(axes, METRICS):
        xk = np.array([r["kin"][key] for r in rows], float)
        ya = np.array([r[arch][key] for r in rows], float)
        ok = np.isfinite(xk) & np.isfinite(ya)
        xk, ya = xk[ok], ya[ok]
        ids = [r["mouse"] for r, o in zip(rows, ok) if o]

        for xv, yv, mid in zip(xk, ya, ids):
            ax.scatter(xv, yv, s=55, color="#3182bd", zorder=3)
            ax.annotate(f"M{mid}", (xv, yv), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        r_p = p_p = rho = p_s = np.nan
        if len(xk) >= 3:
            r_p, p_p = pearsonr(xk, ya)
            rho, p_s = spearmanr(xk, ya)
            sl, ic = np.polyfit(xk, ya, 1)
            xs = np.array([xk.min(), xk.max()])
            ax.plot(xs, sl * xs + ic, color="crimson", lw=1.3, zorder=2)
        ax.set_title(f"{label}\nPearson r={r_p:.2f} (p={p_p:.3f})   "
                     f"Spearman ρ={rho:.2f} (p={p_s:.3f})", fontsize=10)
        ax.set_xlabel(f"Kinematics {label}", fontsize=9)
        ax.set_ylabel(f"{arch.upper()} hidden {label}", fontsize=9)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.2, ls="--")
        summary.append((label, len(xk), r_p, p_p, rho, p_s))

    axes[-1].set_visible(False)
    fig.suptitle(f"{arch.upper()} hidden-state vs Kinematics rotational metrics "
                 f"— per-mouse (n={len(rows)} sim mice, best-8)", fontsize=13)
    plt.tight_layout()
    out = OUT / fname
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")
    return summary


def print_summary(arch, summary):
    print(f"\n=== {arch.upper()} hidden vs kinematics ===")
    print(f"{'metric':<26} {'n':>3} {'Pearson r':>10} {'p':>7} {'Spearman':>9} {'p':>7}")
    for label, n, r_p, p_p, rho, p_s in summary:
        print(f"{label:<26} {n:>3} {r_p:>10.2f} {p_p:>7.3f} {rho:>9.2f} {p_s:>7.3f}")


def main():
    OUT.mkdir(exist_ok=True)
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)

    # infer dims from any reach
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    input_size  = any_reach[0].shape[1]
    output_size = any_reach[1].shape[1]

    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(input_size, output_size)
    print(f"Loaded RNN + MLP (input={input_size}, output={output_size})\n")

    rows = []
    for m in sorted(by_mouse, key=int):
        res = mouse_metrics(by_mouse[m], scaler, models)
        if res is None or any(res[k] is None for k in ("rnn", "mlp", "kin")):
            print(f"  M{m}: skipped (too few reaches / analysis failed)")
            continue
        rows.append({"mouse": m, "rnn": res["rnn"], "mlp": res["mlp"], "kin": res["kin"]})
        print(f"  M{m}: {len(by_mouse[m])} reaches  "
              f"rnn_circ={res['rnn']['circ']:.3f}  mlp_circ={res['mlp']['circ']:.3f}  "
              f"kin_circ={res['kin']['circ']:.3f}")

    print(f"\n{len(rows)} mice usable.")
    if len(rows) < 3:
        print("Not enough mice for correlation."); return

    for arch in ("rnn", "mlp"):
        summary = scatter_figure(rows, arch, f"metric_corr_{arch}_hidden.png")
        print_summary(arch, summary)


if __name__ == "__main__":
    main()
