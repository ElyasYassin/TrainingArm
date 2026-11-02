"""
jpca_analysis.py
================
Collect hidden-state / muscle / kinematic data from trained MLP and RNN
policies, fit jPCA, compute rotation scores, and save phase-plane plots.

Neural representation
---------------------
  RNN : LSTM hidden state h_t (all layers concatenated)
  MLP : activations of the two hidden layers concatenated (forward hooks)

Data types collected
--------------------
  neural      — hidden-layer activations (RNN) or MLP hidden units
  muscle      — env.obs_dict['act']  (32 muscles)
  kinematics  — hand_qpos + hand_qvel + actuator_length + actuator_velocity

Outputs  (all saved to SAVE_DIR)
--------
  jpca_<dtype>_<model>_seed<s>_plane<p>.svg  — jPCA phase planes per seed
  rotation_summary.svg                        — rotation score bar chart
  component_scores.svg                        — per-component breakdown

Seed selection (CLI)
--------------------
  By default all seeds in SEEDS are run for both models.
  Use flags to override per model:

      # run seeds 1-5 for MLP, seeds 1-10 for RNN
      python jpca_analysis.py --mlp-seeds 1 2 3 4 5 --rnn-seeds 1 2 3 4 5 6 7 8 9 10

      # run the same set for both
      python jpca_analysis.py --seeds 1 2 3 4 5

      # run only RNN (skip MLP entirely)
      python jpca_analysis.py --rnn-seeds 1 2 3 4 5 6 7 8 9 10 --mlp-seeds

Configuration
-------------
  Edit the CONFIGURATION block below for paths, then run:
      cd scripts && python jpca_analysis.py [options]
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.stats import ttest_ind

import myosuite  # noqa: F401 — registers CenterReachOut-v0
import gym
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
import jPCA
from jPCA.util import plot_projections, preprocess as _jpca_preprocess

# ---------------------------------------------------------------------------
# Configuration — edit here
# ---------------------------------------------------------------------------
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

MLP_CKPT_TEMPLATE = (
    r"D:\Research_Computational_Neuroscience\checkpoints\final_checkpoints"
    r"\MLP-seed-{seed}-final-reward-final_10000000_steps.zip"
)
RNN_CKPT_TEMPLATE = (
    r"D:\Research_Computational_Neuroscience\checkpoints\final_checkpoints"
    r"\RNN-seed-{seed}-final-reward-final_10000000_steps.zip"
)

NUM_SAMPLES       = 10    # episodes to average per condition per seed
STEPS             = 16    # max steps per episode
TARGET_CONDITIONS = 8     # reach directions
NUM_JPCS          = 4     # jPCA components (= 2 planes)
TSTART            = 0.0   # seconds — jPCA fit window
TEND              = 0.30
SAVE_DIR          = "figures_jpca"
DATA_TYPES        = ["neural", "muscle", "kinematics"]

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def discover_targets(env, want=8, max_trials=5000, atol=1e-4):
    unique = []
    for _ in range(max_trials):
        env.reset()
        p = np.copy(env.obs_dict["obj_pos"])
        if not any(np.allclose(p, q, atol=atol) for q in unique):
            unique.append(p)
            if len(unique) == want:
                break
    if len(unique) < want:
        print(f"  Warning: only found {len(unique)} unique targets")
    return unique


def order_targets(targets):
    center = np.mean(np.array(targets)[:, :2], axis=0)
    angles = [(
        (np.arctan2(p[1] - center[1], p[0] - center[0]) + 2 * np.pi) % (2 * np.pi), i
    ) for i, p in enumerate(targets)]
    return [targets[i] for _, i in sorted(angles)]


def wait_for_target(env, target, atol=1e-4, max_tries=3000):
    for _ in range(max_tries):
        env.reset()
        if np.allclose(env.obs_dict["obj_pos"], target, atol=atol):
            return True
    return False


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(path, env):
    """Load PPO or RecurrentPPO.
    Returns (model, is_rnn).
    """
    try:
        model = RecurrentPPO.load(path, env=env)
        print("    Loaded RecurrentPPO")
        return model, True
    except Exception:
        pass

    model = PPO.load(path, env=env)
    print("    Loaded PPO")
    return model, False


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect_data(model, is_rnn, env, targets, num_samples, steps):
    """
    Run num_samples episodes per condition and average across samples.

    Returns
    -------
    dict  {data_type: {cond_idx: np.ndarray (T, D)}}
    """
    accum = {dt: {i: [] for i in range(len(targets))} for dt in DATA_TYPES}

    for sample_idx in range(num_samples):
        for cond_idx, target in enumerate(targets):
            if not wait_for_target(env, target):
                print(f"      Could not reach target {cond_idx}, skipping")
                continue

            lstm_states   = None
            episode_start = np.array([True])
            ep = {dt: [] for dt in DATA_TYPES}

            for _ in range(steps):
                obs = env.get_obs()

                if is_rnn:
                    action, lstm_states = model.predict(
                        obs, state=lstm_states,
                        episode_start=episode_start, deterministic=True)
                    # h_n: (num_layers, 1, hidden_size) -> flatten
                    neural = lstm_states[0][:, 0, :].flatten()
                else:
                    action, _ = model.predict(obs, deterministic=True)
                    # activations populated by get_distribution() inside predict()
                    try:
                        act0 = model.policy.activations[0][0].detach().cpu().numpy().ravel()
                        act1 = model.policy.activations[1][0].detach().cpu().numpy().ravel()
                        neural = np.concatenate([act0, act1])
                    except Exception:
                        neural = np.zeros(512)

                ep["neural"].append(neural.copy())
                ep["muscle"].append(env.obs_dict["act"].copy())
                ep["kinematics"].append(np.concatenate([
                    env.obs_dict["hand_qpos"].copy(),
                    env.obs_dict["hand_qvel"].copy(),
                    env.sim.data.actuator_length[:].copy(),
                    env.sim.data.actuator_velocity[:].copy(),
                ]))

                obs, _, done, _ = env.step(action)
                episode_start = np.array([done], dtype=bool)
                if done:
                    break

            # Pad to `steps` if episode ended early
            T_ep = len(ep["neural"])
            if T_ep < steps:
                for dt in DATA_TYPES:
                    last = ep[dt][-1] if ep[dt] else np.zeros(1)
                    ep[dt].extend([last.copy()] * (steps - T_ep))

            for dt in DATA_TYPES:
                accum[dt][cond_idx].append(np.array(ep[dt][:steps]))

        print(f"    sample {sample_idx + 1}/{num_samples} done")

    result = {}
    for dt in DATA_TYPES:
        result[dt] = {}
        for cond_idx in range(len(targets)):
            if accum[dt][cond_idx]:
                result[dt][cond_idx] = np.mean(accum[dt][cond_idx], axis=0)
    return result


# ---------------------------------------------------------------------------
# jPCA fitting
# ---------------------------------------------------------------------------

def fit_jpca(data_by_cond, times):
    """
    Fit jPCA to averaged condition data and compute all component scores.

    Parameters
    ----------
    data_by_cond : dict  {cond_idx: (T, D)}
    times        : 1-D np.ndarray, seconds

    Returns
    -------
    jpca_model, projected, rotation_score, components
      rotation_score : float — composite = aspect × monotonicity × speed_consistency
                               × tangentiality × mean_omega × var_ratio (pooled across planes)
      components     : dict — 8 tracked component scores:
        {
          "aspect"            : float  — mean sqrt(λ_min/λ_max) across both planes
          "monotonicity"      : float  — fraction of steps in dominant direction, pooled
          "speed_consistency" : float  — 1/(1+CV) of angular speed, pooled
          "tangentiality"     : float  — mean |sin(φ)| pooled across both planes
          "pca_var_ratio"     : float  — variance in top-6 PCs / total data variance
          "r2_skew"           : float  — R² of the skew-symmetric (rotational) fit
          "r2_full"           : float  — R² of the unconstrained linear fit
          "rgr"               : float  — R²(M_skew) / R²(M_full)
        }
    """
    n_conds = len(data_by_cond)
    D = next(iter(data_by_cond.values())).shape[1]
    num_jpcs = min(NUM_JPCS, D, n_conds - 1)

    datasB = [data_by_cond[i] for i in sorted(data_by_cond.keys())]

    jpca_model = jPCA.JPCA(num_jpcs=num_jpcs)
    projected, full_data_var, pca_var_capt, jpca_var_capt = jpca_model.fit(
        datasB, times=list(times), tstart=TSTART, tend=TEND
    )

    # Angular speeds from M_skew eigenvalues — mean of top-2 (one per plane)
    eigvals = np.linalg.eigvals(jpca_model.M_skew)
    angular_speeds = np.sort(np.abs(eigvals.imag))[::-1]
    a1 = float(angular_speeds[0]) if len(angular_speeds) > 0 else 0.0
    a2 = float(angular_speeds[1]) if len(angular_speeds) > 1 else 0.0

    rotation_score, combined, _ = _composite_rotation_score(
        projected, jpca_var_capt, full_data_var, times)

    pca_vr = float(np.sum(pca_var_capt) / full_data_var) if full_data_var > 1e-12 else 0.0

    dir_score, _, _ = _angle_stats(projected)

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

    return jpca_model, projected, rotation_score, components


def _angle_stats(projected):
    """
    Compute direction score and tangentiality from jPCA projected trajectories.

    Direction score: fraction of (condition, timestep) pairs whose velocity
    vector has a positive projection onto the tangential (CCW) direction —
    i.e., how consistently the population rotates in one direction.

    Tangentiality: mean ratio |v_tangential| / (|v_tangential| + |v_radial|)
    for each jPCA plane.  1.0 = perfectly circular; 0.0 = purely radial.

    Returns (direction_score, tangentiality_p1, tangentiality_p2).
    """
    def _plane_stats(trajs_2d):
        tan_ratios = []
        dot_signs  = []
        for traj in trajs_2d:
            # traj: (T, 2)
            pos = traj[:-1]              # (T-1, 2)
            vel = np.diff(traj, axis=0)  # (T-1, 2)
            r   = np.linalg.norm(pos, axis=1, keepdims=True) + 1e-12
            # tangential direction (CCW): (-y, x) / r
            tang_dir = np.stack([-pos[:, 1], pos[:, 0]], axis=1) / r
            v_tang = np.sum(vel * tang_dir, axis=1)   # signed tangential speed
            v_rad  = np.sum(vel * (pos / r), axis=1)  # signed radial speed
            denom  = np.abs(v_tang) + np.abs(v_rad) + 1e-12
            tan_ratios.extend((np.abs(v_tang) / denom).tolist())
            dot_signs.extend(np.sign(v_tang).tolist())

        tangentiality  = float(np.mean(tan_ratios)) if tan_ratios else 0.0
        dominant_sign  = np.sign(np.mean(dot_signs))
        direction_score = float(np.mean(np.array(dot_signs) == dominant_sign)) \
                          if dot_signs else 0.5
        return direction_score, tangentiality

    n_jpcs = projected[0].shape[1] if projected else 0

    trajs_p1 = [t[:, 0:2] for t in projected] if n_jpcs >= 2 else []
    trajs_p2 = [t[:, 2:4] for t in projected] if n_jpcs >= 4 else []

    ds1, t1 = _plane_stats(trajs_p1) if trajs_p1 else (0.5, 0.0)
    ds2, t2 = _plane_stats(trajs_p2) if trajs_p2 else (0.5, 0.0)

    # Overall direction score = weighted average by tangentiality
    w = t1 + t2 + 1e-12
    dir_score = (ds1 * t1 + ds2 * t2) / w

    return float(dir_score), float(t1), float(t2)


def _plane_metrics(P, dt=1.0, eps=1e-12):
    """
    Geometric rotation quality metrics for one (T, 2) jPCA plane trajectory.

    Returns dict with keys: aspect, monotonicity, speed_consistency, tangentiality, mean_omega.
    Returns None if the trajectory is too short (< 5 points).

    aspect            — sqrt(λ_min/λ_max) of trajectory covariance: 1=circle, 0=line
    monotonicity      — fraction of steps rotating in the dominant direction
    speed_consistency — 1/(1+CV) of |ω|, where CV = std/mean angular speed
    tangentiality     — mean |sin(φ)| where φ = angle between state and velocity
    mean_omega        — mean |ω| (rad/s): average angular speed of the trajectory
    """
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

    return dict(aspect=aspect, monotonicity=mono, speed_consistency=speed_consistency,
                tangentiality=tang, mean_omega=mean_omega)


def _composite_rotation_score(projected, jpca_var_capt, full_data_var, times,
                               num_planes=2):
    """
    Single composite rotation score pooled across both jPCA planes.

    Metrics that are inherently 2-D (aspect) are averaged across planes.
    Metrics derived from angular velocity (monotonicity, speed_consistency,
    tangentiality, mean_omega) are computed from all conditions × both planes
    pooled together.

        var_ratio    = (jPCA variance of plane 1 + plane 2) / full_data_var
        composite    = aspect × monotonicity × speed_consistency
                       × tangentiality × mean_omega × var_ratio

    Returns (model_score, combined_dict, plane_details) where:
      combined_dict  — pooled scalar for each component + the composite score
      plane_details  — list of per-plane dicts (for diagnostic per-plane panels)
    """
    times_arr = np.asarray(times, float)
    dt = float(np.mean(np.diff(times_arr))) if times_arr.size >= 2 else 1.0

    jv = np.asarray(jpca_var_capt, float)
    var_pairs = np.array(
        [jv[i] + jv[i + 1] for i in range(0, len(jv) - 1, 2)],
        dtype=float,
    )[:num_planes]

    combined_var_ratio = float(np.sum(var_pairs) / full_data_var) \
        if full_data_var > 1e-12 else 0.0

    # Per-plane collection — keep for diagnostic plane_details
    plane_details = []
    # Pooled buckets across both planes (aspect averaged separately)
    pooled = dict(monotonicity=[], speed_consistency=[], tangentiality=[], mean_omega=[])
    aspect_vals = []

    for i in range(num_planes):
        x_idx, y_idx = 2 * i, 2 * i + 1
        plane_buckets = dict(aspect=[], monotonicity=[], speed_consistency=[],
                             tangentiality=[], mean_omega=[])
        var_ratio_p = float(var_pairs[i] / full_data_var) if (
            i < len(var_pairs) and full_data_var > 1e-12
        ) else 0.0

        for traj in projected:
            if traj.shape[1] <= y_idx:
                continue
            m = _plane_metrics(traj[:, [x_idx, y_idx]], dt=dt)
            if m is None:
                continue
            for k in plane_buckets:
                plane_buckets[k].append(m[k])

        if not plane_buckets["aspect"]:
            plane_details.append({"score": np.nan, "var_ratio": var_ratio_p,
                                   **{k: np.nan for k in plane_buckets}})
            continue

        plane_means = {k: float(np.mean(v)) for k, v in plane_buckets.items()}
        plane_Q = (plane_means["aspect"] * plane_means["monotonicity"]
                   * plane_means["speed_consistency"] * plane_means["tangentiality"]
                   * plane_means["mean_omega"] * var_ratio_p)
        plane_details.append({"score": float(plane_Q), "var_ratio": var_ratio_p,
                               **plane_means})

        aspect_vals.append(plane_means["aspect"])
        for k in pooled:
            pooled[k].extend(plane_buckets[k])

    if not aspect_vals or not pooled["monotonicity"]:
        return np.nan, {"score": np.nan, "var_ratio": combined_var_ratio,
                        "aspect": np.nan, **{k: np.nan for k in pooled}}, plane_details

    pooled_means = {k: float(np.mean(v)) for k, v in pooled.items()}
    combined_aspect = float(np.mean(aspect_vals))
    Q = (combined_aspect * pooled_means["monotonicity"] * pooled_means["speed_consistency"]
         * pooled_means["tangentiality"] * pooled_means["mean_omega"] * combined_var_ratio)

    combined = {
        "score":     float(Q),
        "aspect":    combined_aspect,
        "var_ratio": combined_var_ratio,
        **pooled_means,
    }
    return float(Q), combined, plane_details


def _compute_rgr(datasB, times, jpca_model, eps=1e-12):
    """
    Rotational Goodness-of-Fit Ratio: R²(M_skew) / R²(M_full).

    Reproduces the same preprocessing used in jpca_model.fit() to recover X and
    X_dot in PCA space, then computes R² for both the skew-symmetric (rotational)
    fit and the unconstrained least-squares fit.

    Returns (rgr, r2_skew, r2_full).  All NaN if the denominator is degenerate.
    """
    times_list = list(times) if not isinstance(times, list) else times
    processed, _, _ = _jpca_preprocess(
        datasB, times_list, tstart=TSTART, tend=TEND,
        pca=True, num_pcs=6, subtract_cc_mean=True,
    )

    X     = np.concatenate([x[:-1] for x in processed])
    X_dot = np.concatenate([np.diff(x, axis=0) for x in processed])

    # Unconstrained fit: X_dot ≈ X @ M_full.T  (same objective form as jPCA)
    M_lstq, _, _, _ = np.linalg.lstsq(X, X_dot, rcond=None)
    M_full = M_lstq.T

    X_dot_mean = X_dot.mean(axis=0, keepdims=True)
    SS_tot = float(np.sum((X_dot - X_dot_mean) ** 2))
    if SS_tot < eps:
        return np.nan, np.nan, np.nan

    SS_res_skew = float(np.sum((X_dot - X @ jpca_model.M_skew.T) ** 2))
    SS_res_full = float(np.sum((X_dot - X @ M_full.T) ** 2))

    r2_skew = 1.0 - SS_res_skew / SS_tot
    r2_full = 1.0 - SS_res_full / SS_tot

    rgr = float(r2_skew / r2_full) if abs(r2_full) > eps else np.nan
    return float(rgr), float(r2_skew), float(r2_full)


def _ttest_str(mlp_vals, rnn_vals):
    """
    Welch t-test (unequal-variance) between RNN and MLP value lists.
    Returns a formatted 2-line annotation string, or None if too few samples.
    """
    if len(mlp_vals) < 2 or len(rnn_vals) < 2:
        return None
    mlp_arr = np.asarray(mlp_vals, float)
    rnn_arr = np.asarray(rnn_vals, float)
    _, p = ttest_ind(rnn_arr, mlp_arr, equal_var=False)
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return f"p={p:.3g}"


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_plane(projected, plane_idx, title, save_path=None, show=False):
    """
    Draw one jPCA phase plane with viridis time-colored trajectories.
    projected: list of (T, num_jpcs) arrays, one per condition.
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(projected)))
    xi = plane_idx * 2

    for traj, color in zip(projected, colors):
        if traj.shape[1] <= xi + 1:
            continue
        x, y = traj[:, xi], traj[:, xi + 1]
        T = len(x)

        pts = np.stack([x, y], axis=1)
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="viridis",
                            norm=plt.Normalize(0, 1), linewidth=2, alpha=0.85)
        lc.set_array(np.linspace(0, 1, T - 1))
        ax.add_collection(lc)

        ax.plot(x[0], y[0], "o", color=color, markersize=5, zorder=5)

        mid = T // 2
        if 0 < mid < T:
            ax.annotate(
                "", xy=(x[mid], y[mid]),
                xytext=(x[mid - 1], y[mid - 1]),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
            )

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
        print(f"    Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_rotation_summary(scores, save_path=None, show=False):
    """Bar chart of rotation scores per data type, MLP vs RNN."""
    n_types = len(DATA_TYPES)
    fig, axes = plt.subplots(1, n_types, figsize=(n_types * 3.5, 4))
    if n_types == 1:
        axes = [axes]

    model_colors = {"MLP": "#ff7f0e", "RNN": "#1f77b4"}
    x_pos = {"MLP": 0, "RNN": 1}

    for ax, dt in zip(axes, DATA_TYPES):
        for model_key, color in model_colors.items():
            vals = scores.get(model_key, {}).get(dt, [])
            if not vals:
                continue
            arr = np.array(vals)
            mean = float(np.mean(arr))
            sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            xv = x_pos[model_key]

            ax.bar(xv, mean, yerr=sem, color=color, alpha=0.75,
                   capsize=6, label=model_key, width=0.5)
            ax.scatter([xv] * len(arr), arr, color="black",
                       s=18, zorder=5, alpha=0.7)

        ann = _ttest_str(scores.get("MLP", {}).get(dt, []),
                         scores.get("RNN", {}).get(dt, []))
        if ann:
            ax.text(0.5, 0.98, ann, transform=ax.transAxes,
                    ha="center", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

        ax.set_title(dt.capitalize(), fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["MLP", "RNN"])
        ax.set_ylabel("Composite rotation score")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75)
               for c in model_colors.values()]
    axes[-1].legend(handles, list(model_colors.keys()), frameon=False)

    plt.suptitle("jPCA Rotation Score — MLP vs RNN (mean +/- SEM across seeds)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_component_scores(comp_scores, save_path=None, show=False):
    """
    Multi-panel bar chart of individual jPCA score components, MLP vs RNN.

    comp_scores : dict
        {model_key: {data_type: {component_name: [values across seeds]}}}
    """
    component_meta = [
        ("aspect",            "Aspect ratio"),
        ("monotonicity",      "Monotonicity"),
        ("speed_consistency", "Speed consistency"),
        ("tangentiality",     "Tangentiality"),
        ("pca_var_ratio",     "PCA variance ratio\n(top-6 PCs)"),
        ("r2_skew",           "R² skew-symmetric\n(M_skew)"),
        ("r2_full",           "R² unconstrained\n(M_full)"),
        ("rgr",               "Rotational goodness\nof fit (RGR)"),
    ]

    model_colors = {"MLP": "#ff7f0e", "RNN": "#1f77b4"}
    x_pos        = {"MLP": 0, "RNN": 1}

    for dt in DATA_TYPES:
        n_comps = len(component_meta)
        ncols = 4
        nrows = (n_comps + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 3.5, nrows * 3.5))
        axes_flat = axes.flatten() if n_comps > 1 else [axes]

        for ax, (comp_key, comp_label) in zip(axes_flat, component_meta):
            for model_key, color in model_colors.items():
                vals = comp_scores.get(model_key, {}).get(dt, {}).get(comp_key, [])
                if not vals:
                    continue
                arr = np.array(vals)
                mean = float(np.mean(arr))
                sem  = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
                xv   = x_pos[model_key]
                ax.bar(xv, mean, yerr=sem, color=color, alpha=0.75,
                       capsize=5, width=0.5)
                ax.scatter([xv] * len(arr), arr, color="black",
                           s=14, zorder=5, alpha=0.7)

            ann = _ttest_str(comp_scores.get("MLP", {}).get(dt, {}).get(comp_key, []),
                             comp_scores.get("RNN", {}).get(dt, {}).get(comp_key, []))
            if ann:
                ax.text(0.5, 0.98, ann, transform=ax.transAxes,
                        ha="center", va="top", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

            ax.set_title(comp_label, fontsize=9)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["MLP", "RNN"], fontsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        # Hide unused panels
        for ax in axes_flat[n_comps:]:
            ax.set_visible(False)

        handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75)
                   for c in model_colors.values()]
        axes_flat[0].legend(handles, list(model_colors.keys()),
                            frameon=False, fontsize=8)

        plt.suptitle(f"jPCA Component Scores — {dt.capitalize()} — MLP vs RNN "
                     f"(mean ± SEM across seeds)", fontsize=11, y=1.01)
        plt.tight_layout()

        if save_path:
            base, ext = os.path.splitext(save_path)
            p = f"{base}_{dt}{ext}"
            plt.savefig(p, dpi=300, bbox_inches="tight")
            print(f"Saved {p}")
        if show:
            plt.show()
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fit jPCA on MLP/RNN policy data and compute rotation scores."
    )
    parser.add_argument(
        "--seeds", nargs="*", type=int, default=None,
        help="Seeds to run for BOTH models (overrides SEEDS config). "
             "If --mlp-seeds or --rnn-seeds are also given, those take priority."
    )
    parser.add_argument(
        "--mlp-seeds", nargs="*", type=int, default=None,
        help="Seeds to run for MLP only (empty list = skip MLP entirely)."
    )
    parser.add_argument(
        "--rnn-seeds", nargs="*", type=int, default=None,
        help="Seeds to run for RNN only (empty list = skip RNN entirely)."
    )
    args = parser.parse_args()

    # Resolve seeds per model
    base_seeds = args.seeds if args.seeds is not None else SEEDS
    mlp_seeds  = args.mlp_seeds if args.mlp_seeds is not None else base_seeds
    rnn_seeds  = args.rnn_seeds if args.rnn_seeds is not None else base_seeds

    model_seeds = {"MLP": mlp_seeds, "RNN": rnn_seeds}
    templates   = {"MLP": MLP_CKPT_TEMPLATE, "RNN": RNN_CKPT_TEMPLATE}

    os.makedirs(SAVE_DIR, exist_ok=True)

    env = gym.make("CenterReachOut-v0")

    print("Discovering reach targets...")
    targets = order_targets(discover_targets(env, want=TARGET_CONDITIONS))
    print(f"Found {len(targets)} targets\n")

    times = list(np.arange(STEPS) * 0.02)  # seconds (dt = 20 ms per action step)

    # scores[model_key][dt] = [rot_score per seed]
    scores = {mk: {dt: [] for dt in DATA_TYPES} for mk in ("MLP", "RNN")}
    # comp_scores[model_key][dt][component] = [value per seed]
    comp_scores = {
        mk: {dt: {k: [] for k in (
            "aspect", "monotonicity", "speed_consistency", "tangentiality",
            "pca_var_ratio", "r2_skew", "r2_full", "rgr",
        )} for dt in DATA_TYPES}
        for mk in ("MLP", "RNN")
    }

    for model_key, tmpl in templates.items():
        seeds = model_seeds[model_key]
        if not seeds:
            print(f"Skipping {model_key} (no seeds specified)")
            continue

        for seed in seeds:
            ckpt = tmpl.format(seed=seed)
            if not os.path.exists(ckpt):
                print(f"  {model_key} seed {seed}: checkpoint not found, skipping")
                continue

            print(f"\n=== {model_key}  seed {seed} ===")
            model, is_rnn = load_model(ckpt, env)

            print("  Collecting data ...")
            data = collect_data(model, is_rnn, env,
                                targets, NUM_SAMPLES, STEPS)

            for dt in DATA_TYPES:
                cond_data = data.get(dt, {})
                if len(cond_data) < 3:
                    print(f"  {dt}: too few conditions, skipping")
                    continue

                try:
                    jpca_model, projected, rot_score, components = \
                        fit_jpca(cond_data, times)

                    scores[model_key][dt].append(rot_score)
                    for k, v in components.items():
                        comp_scores[model_key][dt][k].append(v)

                    vr  = components["var_ratio"]
                    ds  = components["direction_score"]
                    print(f"  {dt}: rot={rot_score:.4f}  "
                          f"var={vr:.3f}  dir={ds:.3f}")

                    n_planes = jpca_model.M_skew.shape[0] // 2
                    for plane in range(min(n_planes, 2)):
                        title = (
                            f"jPCA Plane {plane + 1} — {model_key} seed {seed}"
                            f" ({dt})\nrot={rot_score:.3f}  "
                            f"var={vr:.2f}  dir={ds:.2f}"
                        )
                        fname = (f"jpca_{dt}_{model_key}_seed{seed}"
                                 f"_plane{plane + 1}.svg")
                        plot_plane(projected, plane_idx=plane, title=title,
                                   save_path=os.path.join(SAVE_DIR, fname))

                except Exception as exc:
                    import traceback
                    print(f"  {dt}: jPCA failed — {exc}")
                    traceback.print_exc()

    env.close()

    plot_rotation_summary(
        scores, save_path=os.path.join(SAVE_DIR, "rotation_summary.svg"))

    plot_component_scores(
        comp_scores, save_path=os.path.join(SAVE_DIR, "component_scores.svg"))

    print("\n=== Rotation score summary ===")
    for dt in DATA_TYPES:
        for mk in ("MLP", "RNN"):
            vals = scores[mk][dt]
            if vals:
                arr = np.array(vals)
                print(f"  {mk:4s} {dt:10s}:  "
                      f"mean={np.mean(arr):.4f}  "
                      f"sem={np.std(arr, ddof=1) / np.sqrt(len(arr)):.4f}  "
                      f"n={len(arr)}")
        ann = _ttest_str(scores["MLP"][dt], scores["RNN"][dt])
        if ann:
            print(f"  {'':4s} {dt:10s}:  Welch t-test RNN vs MLP: {ann}")

    print("\n=== Component score summary ===")
    _summary_keys = (
        "aspect", "monotonicity", "speed_consistency", "tangentiality",
        "pca_var_ratio", "r2_skew", "r2_full", "rgr",
    )
    for dt in DATA_TYPES:
        for mk in ("MLP", "RNN"):
            parts = []
            for comp_key in _summary_keys:
                vals = comp_scores[mk][dt][comp_key]
                if vals:
                    arr = np.array(vals)
                    parts.append(f"{comp_key}={np.mean(arr):.3f}")
            if parts:
                print(f"  {mk:4s} {dt:10s}:  " + "  ".join(parts))
        # Significant components (p < 0.05)
        sig = []
        for comp_key in _summary_keys:
            ann = _ttest_str(comp_scores["MLP"][dt][comp_key],
                             comp_scores["RNN"][dt][comp_key])
            if ann and "*" in ann:
                sig.append(f"{comp_key}({ann})")
        if sig:
            print(f"  {'':4s} {dt:10s}:  Significant (p<0.05): " + "  ".join(sig))

    print("\nDone.")


if __name__ == "__main__":
    main()
