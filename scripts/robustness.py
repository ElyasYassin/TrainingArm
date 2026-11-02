"""
robustness.py
=============
RNN vs MLP robustness analysis across multiple seeds and observation-noise levels.

Outputs
-------
robustness_multiseed_boxplots.svg  -- baseline (no noise) metrics, all seeds combined
robustness_noise_sweep.svg         -- per-metric line plots across noise levels

Usage
-----
cd scripts && python robustness.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — change to "TkAgg" if you want pop-up windows
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

import myosuite  # noqa: F401 — registers MyoSuite envs
import gym
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO

# ---------------------------------------------------------------------------
# Configuration — edit here
# ---------------------------------------------------------------------------
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

MLP_CKPT_TEMPLATE = (
    r"D:\Research_Computational_Neuroscience\checkpoints\final_checkpoints"
    r"\MLP-seed-{seed}-jerk-final_10000000_steps.zip"
)
RNN_CKPT_TEMPLATE = (
    r"D:\Research_Computational_Neuroscience\checkpoints\final_checkpoints"
    r"\RNN-seed-{seed}-jerk-final_10000000_steps.zip"
)

NOISE_LEVELS     = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
NUM_EPISODES     = 100
MAX_TIMESTEPS    = 16
TIMESTEP_DUR     = 0.02          # seconds per step

# Set True to also produce a reward-component breakdown figure
SHOW_REWARD_COMPONENTS = True

# Per-direction noise analysis
SHOW_DIRECTION_BREAKDOWN  = True
NUM_DIRECTION_EPISODES    = 10   # episodes per direction
DIRECTION_NOISE_LEVELS    = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

DIRECTION_LABELS = [
    "Right", "Up-right", "Up", "Up-left",
    "Left", "Down-left", "Down", "Down-right",
]
DIRECTION_TARGETS = np.array([
    [ 0.0613, -0.3140, 1.062],  # Right
    [ 0.0379, -0.2574, 1.062],  # Up-right
    [-0.0187, -0.2340, 1.062],  # Up
    [-0.0753, -0.2574, 1.062],  # Up-left
    [-0.0987, -0.3140, 1.062],  # Left
    [-0.0753, -0.3706, 1.062],  # Down-left
    [-0.0187, -0.3940, 1.062],  # Down
    [ 0.0379, -0.3706, 1.062],  # Down-right
])

METRIC_TITLES = {
    "reward":         "Total Episode Reward",
    "muscle":         "Avg Muscle Activity",
    "palm_jerk":      "Palm Jerk (episode sum)",
    "reach_distance": "Final Reach Distance",
    "straightness":   "Path Straightness (chord/arc)",
}

# Individual reward components from get_reward_dict(), with display labels
REWARD_COMPONENT_TITLES = {
    "reach":       "Reach (−10 × dist)",
    "vel":         "Jerk penalty",
    "act":         "Actuation penalty",
    "path":        "Path penalty (sin²θ)",
    "solved":      "Solved (0/1)",
    "smooth_stop": "Smooth stop",
    "precision":   "Precision",
    "dense":       "Dense (weighted total)",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out[0], out[1]
    return out, {}


def _get_muscle_activity_vector(env, obs=None, info=None):
    info = info or {}
    for k in ["muscle_activations", "muscle_activation", "activations", "act"]:
        if k in info:
            v = np.asarray(info[k]).squeeze()
            if v.ndim == 1 and v.size > 0:
                return v
    sim = getattr(env, "sim", None)
    if sim is not None and hasattr(sim, "data") and hasattr(sim.data, "act"):
        v = np.asarray(sim.data.act).squeeze()
        if v.ndim == 1 and v.size > 0:
            return v.copy()
    raise RuntimeError("Could not find muscle activations.")


def _valid(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return arr[np.isfinite(arr)]


def wait_for_target(env, target_pos, atol=1e-4, max_tries=200):
    """Reset until the env cycles to the desired reach target. Returns obs."""
    reach_env = env.unwrapped
    for _ in range(max_tries):
        obs, _ = _safe_reset(env)
        current = reach_env.obs_dict.get("obj_pos", None)
        if current is not None and np.allclose(current, target_pos, atol=atol):
            return obs
    return None


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate_policy_metrics(pi, env, num_episodes=NUM_EPISODES,
                             max_timesteps=MAX_TIMESTEPS):
    """Run `num_episodes` episodes and return episode-level metric arrays.

    Returns
    -------
    dict with keys: reward, muscle, palm_jerk, reach_distance, straightness,
                    and one key per entry in REWARD_COMPONENT_TITLES
    """
    is_recurrent = isinstance(pi, RecurrentPPO)
    reach_env = env.unwrapped

    reward_totals      = []
    muscle_totals      = []
    palm_jerk_totals   = []
    reach_dist_finals  = []
    straightness_scores = []
    rwd_component_totals = {k: [] for k in REWARD_COMPONENT_TITLES}

    for _ in range(num_episodes):
        lstm_states   = None
        episode_start = np.array([True])
        obs, info     = _safe_reset(env)

        ep_reward   = 0.0
        ep_muscle   = 0.0
        ep_jerk     = 0.0
        ep_rwd      = {k: 0.0 for k in REWARD_COMPONENT_TITLES}
        palm_history = []

        if hasattr(env, "obs_dict") and "palm_pos" in env.obs_dict:
            palm_history.append(env.obs_dict["palm_pos"].copy())

        done = False
        for _ in range(max_timesteps):
            if is_recurrent:
                action, lstm_states = pi.predict(
                    obs, state=lstm_states,
                    episode_start=episode_start, deterministic=True,
                )
            else:
                action, _ = pi.predict(obs, deterministic=True)

            step_out = env.step(action)
            if len(step_out) == 5:
                obs, reward, terminated, truncated, info = step_out
                done = terminated or truncated
            else:
                obs, reward, done, info = step_out

            ep_reward += float(reward)

            # Reward components from the env's cached rwd_dict
            rwd = getattr(reach_env, "rwd_dict", {})
            for k in REWARD_COMPONENT_TITLES:
                val = rwd.get(k, 0.0)
                try:
                    ep_rwd[k] += float(np.asarray(val).squeeze())
                except Exception:
                    pass

            try:
                muscle_vec = _get_muscle_activity_vector(env, obs=obs, info=info)
                ep_muscle += float(np.mean(np.abs(muscle_vec)))
            except Exception:
                pass

            if hasattr(env, "last_jerk"):
                ep_jerk += float(np.linalg.norm(
                    np.asarray(env.last_jerk, dtype=np.float64).ravel(), ord=2
                ))

            if hasattr(env, "obs_dict") and "palm_pos" in env.obs_dict:
                palm_history.append(env.obs_dict["palm_pos"].copy())

            episode_start = np.array([False])
            if done:
                break

        reward_totals.append(ep_reward)
        muscle_totals.append(ep_muscle)
        palm_jerk_totals.append(ep_jerk)
        for k in REWARD_COMPONENT_TITLES:
            rwd_component_totals[k].append(ep_rwd[k])

        # Final reach distance
        d = np.nan
        if hasattr(env, "obs_dict"):
            od = env.obs_dict
            if "reach_err" in od:
                d = float(np.linalg.norm(np.asarray(od["reach_err"]).ravel()))
            elif "reach_dist" in od:
                d = float(np.asarray(od["reach_dist"]).squeeze())
        reach_dist_finals.append(d)

        # Straightness: chord / arc  (1.0 = perfectly straight)
        if len(palm_history) >= 2:
            positions  = np.stack(palm_history)
            chord      = float(np.linalg.norm(positions[-1] - positions[0]))
            arc        = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
            straightness = chord / arc if arc > 1e-9 else np.nan
        else:
            straightness = np.nan
        straightness_scores.append(straightness)

    result = {
        "reward":         np.asarray(reward_totals,      dtype=np.float64),
        "muscle":         np.asarray(muscle_totals,      dtype=np.float64),
        "palm_jerk":      np.asarray(palm_jerk_totals,   dtype=np.float64),
        "reach_distance": np.asarray(reach_dist_finals,  dtype=np.float64),
        "straightness":   np.asarray(straightness_scores, dtype=np.float64),
    }
    for k in REWARD_COMPONENT_TITLES:
        result[k] = np.asarray(rwd_component_totals[k], dtype=np.float64)
    return result


def evaluate_per_direction(pi, env, num_episodes=NUM_DIRECTION_EPISODES,
                           max_timesteps=MAX_TIMESTEPS):
    """
    Run `num_episodes` episodes per reach direction and return per-direction arrays.

    Returns
    -------
    dict {metric_key: np.ndarray of shape (n_directions, num_episodes)}
    """
    is_recurrent = isinstance(pi, RecurrentPPO)
    reach_env = env.unwrapped
    n_dir = len(DIRECTION_LABELS)
    results = {k: np.full((n_dir, num_episodes), np.nan) for k in METRIC_TITLES}

    for dir_idx, target in enumerate(DIRECTION_TARGETS):
        for ep_idx in range(num_episodes):
            obs = wait_for_target(env, target)
            if obs is None:
                continue

            lstm_states   = None
            episode_start = np.array([True])
            ep_reward = 0.0
            ep_muscle = 0.0
            ep_jerk   = 0.0
            palm_history = []

            if "palm_pos" in reach_env.obs_dict:
                palm_history.append(reach_env.obs_dict["palm_pos"].copy())

            for _ in range(max_timesteps):
                if is_recurrent:
                    action, lstm_states = pi.predict(
                        obs, state=lstm_states,
                        episode_start=episode_start, deterministic=True)
                else:
                    action, _ = pi.predict(obs, deterministic=True)

                step_out = env.step(action)
                if len(step_out) == 5:
                    obs, reward, terminated, truncated, info = step_out
                    done = terminated or truncated
                else:
                    obs, reward, done, info = step_out

                ep_reward += float(reward)
                try:
                    mv = _get_muscle_activity_vector(env, obs=obs, info=info)
                    ep_muscle += float(np.mean(np.abs(mv)))
                except Exception:
                    pass
                if hasattr(env, "last_jerk"):
                    ep_jerk += float(np.linalg.norm(
                        np.asarray(env.last_jerk, dtype=np.float64).ravel()))
                if "palm_pos" in reach_env.obs_dict:
                    palm_history.append(reach_env.obs_dict["palm_pos"].copy())
                episode_start = np.array([False])
                if done:
                    break

            results["reward"][dir_idx, ep_idx]  = ep_reward
            results["muscle"][dir_idx, ep_idx]  = ep_muscle
            results["palm_jerk"][dir_idx, ep_idx] = ep_jerk

            od = reach_env.obs_dict
            if "reach_err" in od:
                results["reach_distance"][dir_idx, ep_idx] = float(
                    np.linalg.norm(np.asarray(od["reach_err"]).ravel()))
            elif "reach_dist" in od:
                results["reach_distance"][dir_idx, ep_idx] = float(
                    np.asarray(od["reach_dist"]).squeeze())

            if len(palm_history) >= 2:
                pos   = np.stack(palm_history)
                chord = float(np.linalg.norm(pos[-1] - pos[0]))
                arc   = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
                results["straightness"][dir_idx, ep_idx] = \
                    chord / arc if arc > 1e-9 else np.nan

    return results


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _boxplot_panel(ax, rnn_vals, mlp_vals, title):
    ax.boxplot([rnn_vals, mlp_vals], labels=["RNN", "MLP"], showmeans=True)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if len(rnn_vals) > 1 and len(mlp_vals) > 1:
        t_stat, p_val = ttest_ind(rnn_vals, mlp_vals, equal_var=False)
        mean_d = float(np.mean(rnn_vals)) - float(np.mean(mlp_vals))
        ax.text(0.5, 0.98, f"combined p={p_val:.3g}",
                transform=ax.transAxes, ha="center", va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        ax.text(0.5, 0.90, f"mean delta (RNN-MLP)={mean_d:.3g}",
                transform=ax.transAxes, ha="center", va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))


def plot_baseline_boxplots(metrics_by_seed, available_seeds, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.ravel()

    diff_rows = []
    for ax, (key, title) in zip(axes, METRIC_TITLES.items()):
        rnn_all = np.concatenate([_valid(metrics_by_seed[s]["RNN"][key]) for s in available_seeds])
        mlp_all = np.concatenate([_valid(metrics_by_seed[s]["MLP"][key]) for s in available_seeds])
        _boxplot_panel(ax, rnn_all, mlp_all, title)

        rnn_mean, mlp_mean = float(np.mean(rnn_all)), float(np.mean(mlp_all))
        diff_rows.append(dict(
            metric=key,
            rnn_mean=rnn_mean, mlp_mean=mlp_mean,
            mean_diff=rnn_mean - mlp_mean,
            pct_diff=100.0 * (rnn_mean - mlp_mean) / (abs(mlp_mean) + 1e-12),
            rnn_median=float(np.median(rnn_all)),
            mlp_median=float(np.median(mlp_all)),
        ))

    axes[-1].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")
    return diff_rows


def _sweep_stats(noise_sweep, available_seeds, model_key, metric_key):
    means, sems = [], []
    for noise_std in NOISE_LEVELS:
        seed_means = np.array([
            float(np.nanmean(_valid(noise_sweep[noise_std][s][model_key][metric_key])))
            for s in available_seeds
        ], dtype=np.float64)
        seed_means = seed_means[np.isfinite(seed_means)]
        means.append(float(np.mean(seed_means)) if len(seed_means) else np.nan)
        sems.append(float(np.std(seed_means) / np.sqrt(len(seed_means)))
                    if len(seed_means) > 1 else np.nan)
    return np.array(means), np.array(sems)


def plot_noise_sweep(noise_sweep, available_seeds, out_path):
    noise_arr = np.array(NOISE_LEVELS)
    model_styles = {
        "RNN": dict(color="#1f77b4", marker="o", linestyle="-"),
        "MLP": dict(color="#ff7f0e", marker="s", linestyle="--"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.ravel()

    for ax, (key, title) in zip(axes, METRIC_TITLES.items()):
        for model_key, style in model_styles.items():
            means, sems = _sweep_stats(noise_sweep, available_seeds, model_key, key)
            ax.plot(noise_arr, means, label=model_key, **style)
            ax.fill_between(noise_arr, means - sems, means + sems,
                            alpha=0.2, color=style["color"])
        ax.set_title(title)
        ax.set_xlabel("Observation noise sigma")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xticks(noise_arr)

    axes[-1].set_visible(False)
    plt.suptitle(
        "RNN vs MLP: metric degradation across observation noise levels\n"
        "(mean +/- SEM across seeds)", y=1.01
    )
    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Reward component plot
# ---------------------------------------------------------------------------

def plot_reward_components(noise_sweep, available_seeds, out_path):
    """
    One panel per reward component: mean ± SEM of episode sums vs noise level,
    MLP vs RNN, pooled across seeds.
    """
    noise_arr = np.array(NOISE_LEVELS)
    model_styles = {
        "RNN": dict(color="#1f77b4", marker="o", linestyle="-"),
        "MLP": dict(color="#ff7f0e", marker="s", linestyle="--"),
    }

    n = len(REWARD_COMPONENT_TITLES)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 3.5))
    axes = axes.ravel()

    for ax, (key, title) in zip(axes, REWARD_COMPONENT_TITLES.items()):
        for model_key, style in model_styles.items():
            means, sems = [], []
            for noise_std in NOISE_LEVELS:
                vals = np.concatenate([
                    _valid(noise_sweep[noise_std][s][model_key][key])
                    for s in available_seeds
                ])
                means.append(float(np.mean(vals)) if len(vals) else np.nan)
                sems.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                            if len(vals) > 1 else 0.0)
            means = np.array(means)
            sems  = np.array(sems)
            ax.plot(noise_arr, means, label=model_key, **style)
            ax.fill_between(noise_arr, means - sems, means + sems,
                            alpha=0.2, color=style["color"])

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Observation noise σ", fontsize=8)
        ax.set_ylabel("Episode sum", fontsize=8)
        ax.legend(frameon=False, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(noise_arr)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)

    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle(
        "Reward component breakdown vs observation noise  (mean ± SEM across seeds × episodes)",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Per-direction noise plot
# ---------------------------------------------------------------------------

def plot_direction_noise(dir_sweep, available_seeds, out_path):
    """
    3 × 2 grid: rows = (reward, reach_distance, straightness), cols = (MLP, RNN).
    Each panel shows one line per reach direction across DIRECTION_NOISE_LEVELS.
    dir_sweep[noise][seed][model_key] = {metric: (n_dirs, n_eps) array}
    """
    metrics_to_plot = ["reward", "reach_distance", "straightness"]
    noise_arr = np.array(DIRECTION_NOISE_LEVELS)
    n_dir     = len(DIRECTION_LABELS)
    colors    = plt.cm.tab10(np.linspace(0, 0.9, n_dir))

    fig, axes = plt.subplots(len(metrics_to_plot), 2,
                             figsize=(13, len(metrics_to_plot) * 3.2),
                             sharex=True)

    for row, metric in enumerate(metrics_to_plot):
        for col, model_key in enumerate(["MLP", "RNN"]):
            ax = axes[row, col]

            for dir_idx, (label, color) in enumerate(zip(DIRECTION_LABELS, colors)):
                # Mean across seeds for each noise level
                dir_means = []
                for noise_std in DIRECTION_NOISE_LEVELS:
                    seed_vals = []
                    for seed in available_seeds:
                        arr = _valid(dir_sweep[noise_std][seed][model_key][metric][dir_idx])
                        if len(arr):
                            seed_vals.append(float(np.mean(arr)))
                    dir_means.append(float(np.mean(seed_vals)) if seed_vals else np.nan)

                ax.plot(noise_arr, dir_means,
                        color=color, marker="o", linewidth=1.8,
                        markersize=4, label=label)

            ax.set_title(f"{METRIC_TITLES[metric]} — {model_key}", fontsize=9)
            ax.set_ylabel(METRIC_TITLES[metric], fontsize=8)
            if row == len(metrics_to_plot) - 1:
                ax.set_xlabel("Observation noise σ", fontsize=8)
            ax.set_xticks(noise_arr)
            ax.tick_params(labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, alpha=0.2)

    # Single legend on the right of the top-right panel
    handles, labels = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend(handles, labels, fontsize=7, frameon=False,
                      loc="upper left", bbox_to_anchor=(1.02, 1))

    plt.suptitle(
        "Per-direction metric degradation vs observation noise  (mean across seeds)",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    env = gym.make("CenterReachOut-v0")
    # MyoSuite registers max_episode_steps → gym wraps in TimeLimit. Wrapper.__getattr__
    # forwards reads to the inner env but assignments stay on the wrapper, so
    # obs_noise_std must be set on the unwrapped CenterReachOut env.
    reach_env = env.unwrapped

    # ── Discover valid seeds ────────────────────────────────────────────────
    available_seeds = []
    for seed in SEEDS:
        mlp_path = MLP_CKPT_TEMPLATE.format(seed=seed)
        rnn_path = RNN_CKPT_TEMPLATE.format(seed=seed)
        if os.path.exists(mlp_path) and os.path.exists(rnn_path):
            available_seeds.append(seed)
        else:
            print(f"seed {seed}: missing checkpoint(s), skipping")

    if not available_seeds:
        raise FileNotFoundError("No valid seeds found — check checkpoint paths.")
    print(f"Using seeds: {available_seeds}\n")

    # ── Load all policies once ─────────────────────────────────────────────
    policies = {}
    for seed in available_seeds:
        policies[seed] = {
            "MLP": PPO.load(MLP_CKPT_TEMPLATE.format(seed=seed), env=env),
            "RNN": RecurrentPPO.load(RNN_CKPT_TEMPLATE.format(seed=seed), env=env),
        }
        print(f"  loaded seed {seed}")
    print()

    # ── Baseline evaluation (no noise) ────────────────────────────────────
    print("=== Baseline evaluation (obs_noise_std=0) ===")
    metrics_by_seed = {}
    for seed in available_seeds:
        reach_env.obs_noise_std = 0.0
        mlp_m = evaluate_policy_metrics(policies[seed]["MLP"], env)
        rnn_m = evaluate_policy_metrics(policies[seed]["RNN"], env)
        metrics_by_seed[seed] = {"MLP": mlp_m, "RNN": rnn_m}
        print(
            f"  seed {seed}: "
            f"reward MLP={np.mean(mlp_m['reward']):.2f} RNN={np.mean(rnn_m['reward']):.2f} | "
            f"straight MLP={np.nanmean(mlp_m['straightness']):.3f} "
            f"RNN={np.nanmean(rnn_m['straightness']):.3f}"
        )

    # Per-seed p-values
    print("\nPer-seed p-values (RNN vs MLP):")
    for key, title in METRIC_TITLES.items():
        print(f"\n  {title}")
        for seed in available_seeds:
            rnn_v = _valid(metrics_by_seed[seed]["RNN"][key])
            mlp_v = _valid(metrics_by_seed[seed]["MLP"][key])
            if len(rnn_v) > 1 and len(mlp_v) > 1:
                t, p = ttest_ind(rnn_v, mlp_v, equal_var=False)
                print(f"    seed {seed}: t={t:.3f}, p={p:.4g}")
            else:
                print(f"    seed {seed}: insufficient samples")

    # Boxplots
    diff_rows = plot_baseline_boxplots(
        metrics_by_seed, available_seeds,
        "robustness_multiseed_boxplots.svg"
    )

    print("\nCombined numeric differences (RNN - MLP):")
    for row in diff_rows:
        print(
            f"  {row['metric']}: "
            f"mean RNN={row['rnn_mean']:.4g}, MLP={row['mlp_mean']:.4g}, "
            f"delta={row['mean_diff']:.4g} ({row['pct_diff']:.1f}%)"
        )

    # ── Noise sweep ────────────────────────────────────────────────────────
    print("\n=== Noise sweep ===")
    noise_sweep = {}
    for noise_std in NOISE_LEVELS:
        reach_env.obs_noise_std = noise_std
        print(f"noise sigma={noise_std:.2f}")
        seed_results = {}
        for seed in available_seeds:
            mlp_m = evaluate_policy_metrics(policies[seed]["MLP"], env)
            rnn_m = evaluate_policy_metrics(policies[seed]["RNN"], env)
            seed_results[seed] = {"MLP": mlp_m, "RNN": rnn_m}
            print(
                f"  seed {seed}: "
                f"reward MLP={np.mean(mlp_m['reward']):.2f} RNN={np.mean(rnn_m['reward']):.2f} | "
                f"straight MLP={np.nanmean(mlp_m['straightness']):.3f} "
                f"RNN={np.nanmean(rnn_m['straightness']):.3f}"
            )
        noise_sweep[noise_std] = seed_results
        print(f"  --> sigma={noise_std:.2f} done\n")

    reach_env.obs_noise_std = 0.0

    # Noise sweep plots
    plot_noise_sweep(noise_sweep, available_seeds, "robustness_noise_sweep.svg")

    if SHOW_REWARD_COMPONENTS:
        plot_reward_components(noise_sweep, available_seeds,
                               "robustness_reward_components.svg")

    # Per-noise-level p-values
    print("\nPer-noise-level Welch t-test p-values (RNN vs MLP, pooled across seeds):")
    for key, title in METRIC_TITLES.items():
        print(f"\n  {title}")
        for noise_std in NOISE_LEVELS:
            rnn_pool = np.concatenate([
                _valid(noise_sweep[noise_std][s]["RNN"][key]) for s in available_seeds
            ])
            mlp_pool = np.concatenate([
                _valid(noise_sweep[noise_std][s]["MLP"][key]) for s in available_seeds
            ])
            if len(rnn_pool) > 1 and len(mlp_pool) > 1:
                t, p = ttest_ind(rnn_pool, mlp_pool, equal_var=False)
                rnn_m = float(np.mean(rnn_pool))
                mlp_m = float(np.mean(mlp_pool))
                print(
                    f"    sigma={noise_std:.2f}: "
                    f"RNN={rnn_m:.4g}, MLP={mlp_m:.4g}, "
                    f"delta={rnn_m - mlp_m:.4g}, t={t:.3f}, p={p:.4g}"
                )
            else:
                print(f"    sigma={noise_std:.2f}: insufficient samples")

    # ── Per-direction noise breakdown ──────────────────────────────────────
    if SHOW_DIRECTION_BREAKDOWN:
        print("\n=== Per-direction noise analysis ===")
        dir_sweep = {}
        for noise_std in DIRECTION_NOISE_LEVELS:
            reach_env.obs_noise_std = noise_std
            print(f"  sigma={noise_std:.2f}")
            dir_sweep[noise_std] = {}
            for seed in available_seeds:
                dir_sweep[noise_std][seed] = {}
                for model_key, pi in policies[seed].items():
                    dir_sweep[noise_std][seed][model_key] = \
                        evaluate_per_direction(pi, env)
                    print(f"    {model_key} seed {seed} done")

        reach_env.obs_noise_std = 0.0
        plot_direction_noise(dir_sweep, available_seeds,
                             "robustness_direction_noise.svg")

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
