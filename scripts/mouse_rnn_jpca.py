"""
Mouse RNN jPCA Analysis
========================
Loads the trained GRU (muscle_predictor_best.pt + muscle_scaler.pkl),
runs each of the 10 reach trials as a full sequence, and extracts three
population signals:

  hidden   — GRU last-layer hidden states at each timestep  (neural analog)
  muscle   — predicted muscle activations
  proprio  — proprioceptive input features (angles, speeds, hand/elbow pos)

jPCA is fit on each signal type across all trials (conditions) using the
exact same fit_jpca / rotation-score / plotting logic as jpca_analysis.py.

Usage:
    cd scripts && python mouse_rnn_jpca.py
"""
from __future__ import annotations

import os
import sys
import pickle
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import jPCA
from jPCA.util import preprocess as _jpca_preprocess

# ── import helpers from the training script ───────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from mouse_rnn_training import (
    parse_sto, parse_csv, classify_columns,
    MuscleRNN,
    DATA_DIR, N_TRIALS,
    HIDDEN_SIZE, NUM_LAYERS, DROPOUT, RNN_TYPE,
    FUTURE_HORIZON, USE_FUTURE_JOINTS,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH  = Path(__file__).parent / "muscle_predictor_best.pt"
SCALER_PATH = Path(__file__).parent / "muscle_scaler.pkl"
SAVE_DIR    = Path(__file__).parent / "figures_mouse_jpca"

NUM_JPCS   = 4      # jPCA components (= 2 planes)
TSTART     = 0.0    # seconds — jPCA fit window start
TEND       = 0.28   # seconds — jPCA fit window end (< total trial length)

DATA_TYPES = ["hidden", "muscle", "proprio"]
DEVICE     = "cpu"

# ---------------------------------------------------------------------------
# GRU forward pass — extract per-timestep signals for one full trial
# ---------------------------------------------------------------------------

def extract_trial_signals(
    model: MuscleRNN,
    scaler,
    trial_idx: int,
) -> dict[str, np.ndarray]:
    """
    Run the full trial (no windowing) through the GRU and return:
        hidden  (T, hidden_size)  — last-layer hidden states
        muscle  (T, n_act)        — predicted activations
        proprio (T, 18)           — joint angles + speeds + hand + elbow (current state only)
        time    (T,)              — time axis in seconds
    """
    sto_path = DATA_DIR / f"muscle_solution_adjusted_kinematics_{trial_idx}.sto"
    csv_path = DATA_DIR / f"muscle_kinematics_adjusted_kinematics_{trial_idx}.csv"

    sto = parse_sto(sto_path)
    csv = parse_csv(csv_path)

    angle_cols, speed_cols, _ = classify_columns(sto)
    T = min(len(sto["time"]), len(csv["time"]))
    H = FUTURE_HORIZON

    def col_arr(d, cols, sl):
        return np.stack([d[c][sl] for c in cols], axis=1)

    T_valid = T - H if H > 0 else T
    cur = slice(0, T_valid)

    angles = col_arr(sto, angle_cols, cur)
    speeds = col_arr(sto, speed_cols,  cur)

    hand_cur  = np.stack([csv["handm_x"][cur], csv["handm_y"][cur], csv["handm_z"][cur]], axis=1)
    elbow_cur = np.stack([csv["elbow_x"][cur], csv["elbow_y"][cur], csv["elbow_z"][cur]], axis=1)

    parts = [angles, speeds, hand_cur, elbow_cur]

    if USE_FUTURE_JOINTS and H > 0:
        fut = slice(H, T_valid + H)
        parts.append(col_arr(sto, angle_cols, fut))
        parts.append(col_arr(sto, speed_cols,  fut))

    proprio_raw = np.concatenate([angles, speeds, hand_cur, elbow_cur], axis=1)
    X_full = np.concatenate(parts, axis=1).astype(np.float32)

    X_scaled = scaler.transform(X_full).astype(np.float32)

    # Full-sequence forward pass (batch=1, seq=T-H)
    x_tensor = torch.from_numpy(X_scaled).unsqueeze(0)  # (1, T-H, features)
    model.eval()
    with torch.no_grad():
        rnn_out, _ = model.rnn(x_tensor)        # (1, T-H, hidden)
        pred_act   = model.head(rnn_out)         # (1, T-H, n_act)

    hidden = rnn_out.squeeze(0).numpy()         # (T-H, hidden)
    muscle = pred_act.squeeze(0).numpy()        # (T-H, n_act)
    time   = sto["time"][cur]                   # (T-H,)

    return {"hidden": hidden, "muscle": muscle, "proprio": proprio_raw, "time": time}


# ---------------------------------------------------------------------------
# jPCA fitting (mirrors jpca_analysis.py exactly)
# ---------------------------------------------------------------------------

def _plane_metrics(P, dt=1.0, eps=1e-12):
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[0] < 5:
        return None
    Pc = P - P.mean(axis=0, keepdims=True)
    evals = np.linalg.eigvalsh(np.cov(Pc.T))
    aspect = float(np.sqrt((evals[0] + eps) / (evals[-1] + eps)))
    theta = np.unwrap(np.arctan2(Pc[:, 1], Pc[:, 0]))
    omega = np.diff(theta) / dt
    if omega.size < 3:
        return None
    mean_omega = float(np.mean(np.abs(omega)))
    dominant = float(np.sign(np.median(omega))) or 1.0
    mono = float(np.mean(np.sign(omega) == dominant))
    speed_consistency = float(1.0 / (1.0 + np.std(omega) / (mean_omega + eps)))
    V = (Pc[2:] - Pc[:-2]) / (2.0 * dt)
    X = Pc[1:-1]
    valid = (np.linalg.norm(X, axis=1) > eps) & (np.linalg.norm(V, axis=1) > eps)
    if not np.any(valid):
        return None
    dot   = np.sum(X[valid] * V[valid], axis=1)
    cross = X[valid, 0] * V[valid, 1] - X[valid, 1] * V[valid, 0]
    tang  = float(np.mean(np.abs(np.sin(np.arctan2(cross, dot)))))
    return dict(aspect=aspect, monotonicity=mono,
                speed_consistency=speed_consistency,
                tangentiality=tang, mean_omega=mean_omega)


def _angle_stats(projected):
    def _plane_stats(trajs_2d):
        tan_ratios, dot_signs = [], []
        for traj in trajs_2d:
            pos = traj[:-1]; vel = np.diff(traj, axis=0)
            r = np.linalg.norm(pos, axis=1, keepdims=True) + 1e-12
            tang_dir = np.stack([-pos[:, 1], pos[:, 0]], axis=1) / r
            v_tang = np.sum(vel * tang_dir, axis=1)
            v_rad  = np.sum(vel * (pos / r), axis=1)
            denom  = np.abs(v_tang) + np.abs(v_rad) + 1e-12
            tan_ratios.extend((np.abs(v_tang) / denom).tolist())
            dot_signs.extend(np.sign(v_tang).tolist())
        tangentiality = float(np.mean(tan_ratios)) if tan_ratios else 0.0
        dominant = np.sign(np.mean(dot_signs))
        direction_score = float(np.mean(np.array(dot_signs) == dominant)) \
                          if dot_signs else 0.5
        return direction_score, tangentiality

    n_jpcs = projected[0].shape[1] if projected else 0
    trajs_p1 = [t[:, 0:2] for t in projected] if n_jpcs >= 2 else []
    trajs_p2 = [t[:, 2:4] for t in projected] if n_jpcs >= 4 else []
    ds1, t1 = _plane_stats(trajs_p1) if trajs_p1 else (0.5, 0.0)
    ds2, t2 = _plane_stats(trajs_p2) if trajs_p2 else (0.5, 0.0)
    w = t1 + t2 + 1e-12
    return float((ds1 * t1 + ds2 * t2) / w), float(t1), float(t2)


def _composite_rotation_score(projected, jpca_var_capt, full_data_var,
                               times, num_planes=2):
    times_arr = np.asarray(times, float)
    dt = float(np.mean(np.diff(times_arr))) if times_arr.size >= 2 else 1.0
    jv = np.asarray(jpca_var_capt, float)
    var_pairs = np.array(
        [jv[i] + jv[i + 1] for i in range(0, len(jv) - 1, 2)], dtype=float
    )[:num_planes]
    combined_var_ratio = float(np.sum(var_pairs) / full_data_var) \
        if full_data_var > 1e-12 else 0.0

    plane_details, pooled, aspect_vals = [], dict(
        monotonicity=[], speed_consistency=[], tangentiality=[], mean_omega=[]
    ), []

    for i in range(num_planes):
        xi, yi = 2 * i, 2 * i + 1
        plane_buckets = dict(aspect=[], monotonicity=[],
                             speed_consistency=[], tangentiality=[], mean_omega=[])
        vr_p = float(var_pairs[i] / full_data_var) if (
            i < len(var_pairs) and full_data_var > 1e-12) else 0.0

        for traj in projected:
            if traj.shape[1] <= yi:
                continue
            m = _plane_metrics(traj[:, [xi, yi]], dt=dt)
            if m:
                for k in plane_buckets:
                    plane_buckets[k].append(m[k])

        if not plane_buckets["aspect"]:
            plane_details.append({"score": np.nan, "var_ratio": vr_p,
                                   **{k: np.nan for k in plane_buckets}})
            continue

        pm = {k: float(np.mean(v)) for k, v in plane_buckets.items()}
        Q_p = (pm["aspect"] * pm["monotonicity"] * pm["speed_consistency"]
               * pm["tangentiality"] * pm["mean_omega"] * vr_p)
        plane_details.append({"score": float(Q_p), "var_ratio": vr_p, **pm})
        aspect_vals.append(pm["aspect"])
        for k in pooled:
            pooled[k].extend(plane_buckets[k])

    if not aspect_vals or not pooled["monotonicity"]:
        return np.nan, {"score": np.nan, "var_ratio": combined_var_ratio,
                        "aspect": np.nan, **{k: np.nan for k in pooled}}, plane_details

    pm = {k: float(np.mean(v)) for k, v in pooled.items()}
    ca = float(np.mean(aspect_vals))
    Q = (ca * pm["monotonicity"] * pm["speed_consistency"]
         * pm["tangentiality"] * pm["mean_omega"] * combined_var_ratio)
    combined = {"score": float(Q), "aspect": ca, "var_ratio": combined_var_ratio, **pm}
    return float(Q), combined, plane_details


def _compute_rgr(datasB, times, jpca_model, eps=1e-12):
    times_list = list(times)
    tstart = _snap(TSTART, times_list)
    tend   = _snap(TEND,   times_list)
    processed, _, _ = _jpca_preprocess(
        datasB, times_list, tstart=tstart, tend=tend,
        pca=True, num_pcs=6, subtract_cc_mean=True,
    )
    X     = np.concatenate([x[:-1] for x in processed])
    X_dot = np.concatenate([np.diff(x, axis=0) for x in processed])
    M_lstq, _, _, _ = np.linalg.lstsq(X, X_dot, rcond=None)
    M_full = M_lstq.T
    X_dot_mean = X_dot.mean(axis=0, keepdims=True)
    SS_tot = float(np.sum((X_dot - X_dot_mean) ** 2))
    if SS_tot < eps:
        return np.nan, np.nan, np.nan
    r2_skew = 1.0 - float(np.sum((X_dot - X @ jpca_model.M_skew.T) ** 2)) / SS_tot
    r2_full = 1.0 - float(np.sum((X_dot - X @ M_full.T) ** 2)) / SS_tot
    rgr = float(r2_skew / r2_full) if abs(r2_full) > eps else np.nan
    return rgr, float(r2_skew), float(r2_full)


def _snap(val: float, times_list: list) -> float:
    """Return the element of times_list closest to val."""
    return min(times_list, key=lambda t: abs(t - val))


def fit_jpca(data_by_cond: dict, times: np.ndarray):
    """
    Fit jPCA and return (jpca_model, projected, rotation_score, components).
    Mirrors jpca_analysis.fit_jpca exactly.
    """
    n_conds = len(data_by_cond)
    D = next(iter(data_by_cond.values())).shape[1]
    num_jpcs = min(NUM_JPCS, D, n_conds - 1)

    datasB    = [data_by_cond[i] for i in sorted(data_by_cond)]
    times_list = list(times)
    # jPCA does an exact list.index() lookup, so snap to nearest actual values
    tstart = _snap(TSTART, times_list)
    tend   = _snap(TEND,   times_list)

    jpca_model = jPCA.JPCA(num_jpcs=num_jpcs)
    projected, full_data_var, pca_var_capt, jpca_var_capt = jpca_model.fit(
        datasB, times=times_list, tstart=tstart, tend=tend
    )
    print(f"    jPCA: {len(datasB)} conditions in → {len(projected)} trajectories out")

    rot_score, combined, _ = _composite_rotation_score(
        projected, jpca_var_capt, full_data_var, times
    )
    pca_vr = float(np.sum(pca_var_capt) / full_data_var) \
             if full_data_var > 1e-12 else 0.0
    rgr, r2_skew, r2_full = _compute_rgr(datasB, times, jpca_model)

    components = {
        "aspect":            combined.get("aspect", np.nan),
        "monotonicity":      combined.get("monotonicity", np.nan),
        "speed_consistency": combined.get("speed_consistency", np.nan),
        "tangentiality":     combined.get("tangentiality", np.nan),
        "pca_var_ratio":     pca_vr,
        "r2_skew":           r2_skew,
        "r2_full":           r2_full,
        "rgr":               rgr,
    }
    return jpca_model, projected, rot_score, components


# ---------------------------------------------------------------------------
# Plotting (matches jpca_analysis.plot_plane)
# ---------------------------------------------------------------------------

def plot_plane(projected, plane_idx, title, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(projected)))
    xi = plane_idx * 2

    for traj, color in zip(projected, colors):
        if traj.shape[1] <= xi + 1:
            continue
        x, y = traj[:, xi], traj[:, xi + 1]
        T = len(x)
        pts  = np.stack([x, y], axis=1)
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="viridis",
                            norm=plt.Normalize(0, 1), linewidth=2, alpha=0.85)
        lc.set_array(np.linspace(0, 1, T - 1))
        ax.add_collection(lc)
        ax.plot(x[0], y[0], "o", color=color, markersize=5, zorder=5)
        mid = T // 2
        if 0 < mid < T:
            ax.annotate("", xy=(x[mid], y[mid]),
                        xytext=(x[mid - 1], y[mid - 1]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.5))

    ax.autoscale()
    ax.set_xlabel(f"jPC{xi + 1}")
    ax.set_ylabel(f"jPC{xi + 2}")
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


def plot_component_summary(all_components: dict, save_path=None):
    """
    Bar chart of each jPCA component across the three data types.
    all_components: {data_type: {component: value}}
    """
    comp_keys = [
        ("aspect",            "Aspect ratio"),
        ("monotonicity",      "Monotonicity"),
        ("speed_consistency", "Speed consistency"),
        ("tangentiality",     "Tangentiality"),
        ("pca_var_ratio",     "PCA var ratio"),
        ("r2_skew",           "R² skew (M_skew)"),
        ("r2_full",           "R² full (M_full)"),
        ("rgr",               "RGR"),
    ]
    colors = {"hidden": "#1f77b4", "muscle": "#ff7f0e", "proprio": "#2ca02c"}
    ncols, nrows = 4, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 3.5))
    axes_flat = axes.flatten()

    for ax, (ck, clabel) in zip(axes_flat, comp_keys):
        xs, ys, cols = [], [], []
        for xi, dt in enumerate(DATA_TYPES):
            val = all_components.get(dt, {}).get(ck, np.nan)
            xs.append(xi)
            ys.append(float(val) if not np.isnan(val) else 0.0)
            cols.append(colors[dt])
        ax.bar(xs, ys, color=cols, alpha=0.75, width=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(DATA_TYPES, fontsize=8)
        ax.set_title(clabel, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes_flat[len(comp_keys):]:
        ax.set_visible(False)

    plt.suptitle("Mouse RNN — jPCA Component Scores by Data Type", fontsize=11, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    SAVE_DIR.mkdir(exist_ok=True)

    # ── load model + scaler ───────────────────────────────────────────────────
    print(f"Loading scaler from {SCALER_PATH}")
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    input_size = scaler.n_features_in_

    sto = parse_sto(DATA_DIR / "muscle_solution_adjusted_kinematics_1.sto")
    _, _, act_cols = classify_columns(sto)
    output_size = len(act_cols)

    print(f"Model: input={input_size}  output={output_size}")
    model = MuscleRNN(input_size, output_size).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"Loaded model from {MODEL_PATH}\n")

    # ── collect signals for all trials ───────────────────────────────────────
    print(f"Extracting signals from {N_TRIALS} trials...")
    all_signals: dict[str, dict[int, np.ndarray]] = {dt: {} for dt in DATA_TYPES}
    time_ref = None

    for i in range(1, N_TRIALS + 1):
        sig = extract_trial_signals(model, scaler, i)
        all_signals["hidden"][i - 1] = sig["hidden"]
        all_signals["muscle"][i - 1] = sig["muscle"]
        all_signals["proprio"][i - 1] = sig["proprio"]
        if time_ref is None:
            time_ref = sig["time"].astype(float)
        print(f"  Trial {i:2d}: hidden={sig['hidden'].shape}  "
              f"muscle={sig['muscle'].shape}  proprio={sig['proprio'].shape}")

    # Build time axis (seconds from trial start)
    times = time_ref - time_ref[0]

    # ── fit jPCA per data type ────────────────────────────────────────────────
    print(f"\nFitting jPCA (TSTART={TSTART}, TEND={TEND}) ...\n")
    all_components: dict[str, dict] = {}

    for dt in DATA_TYPES:
        data_by_cond = all_signals[dt]
        n_conds = len(data_by_cond)
        if n_conds < 3:
            print(f"  {dt}: too few conditions ({n_conds}), skipping")
            continue

        try:
            jpca_model, projected, rot_score, components = fit_jpca(data_by_cond, times)
            all_components[dt] = components

            print(f"  {dt:8s}  rot_score={rot_score:.4f}  "
                  f"rgr={components['rgr']:.3f}  "
                  f"r2_skew={components['r2_skew']:.3f}  "
                  f"r2_full={components['r2_full']:.3f}")

            n_planes = jpca_model.M_skew.shape[0] // 2
            for plane in range(min(n_planes, 2)):
                title = (f"jPCA Plane {plane + 1} — Mouse RNN ({dt})\n"
                         f"rot={rot_score:.3f}  rgr={components['rgr']:.3f}")
                fname = SAVE_DIR / f"jpca_{dt}_plane{plane + 1}.svg"
                plot_plane(projected, plane_idx=plane, title=title,
                           save_path=str(fname))

        except Exception as exc:
            import traceback
            print(f"  {dt}: jPCA failed — {exc}")
            traceback.print_exc()

    # ── summary plot ─────────────────────────────────────────────────────────
    plot_component_summary(
        all_components,
        save_path=str(SAVE_DIR / "component_summary.svg"),
    )

    # ── printed summary ───────────────────────────────────────────────────────
    print("\n=== Summary ===")
    comp_keys = ["aspect", "monotonicity", "speed_consistency",
                 "tangentiality", "pca_var_ratio", "r2_skew", "r2_full", "rgr"]
    for dt in DATA_TYPES:
        if dt not in all_components:
            continue
        parts = [f"{k}={all_components[dt][k]:.3f}" for k in comp_keys]
        print(f"  {dt:8s}:  " + "  ".join(parts))

    print(f"\nFigures saved to {SAVE_DIR}/")


if __name__ == "__main__":
    main()
