"""
trajectory_profile.py — Collect and plot palm trajectory profiles for all 8 reach directions.

Supports SB3 PPO and sb3_contrib RecurrentPPO checkpoints.

Usage (single model):
    python trajectory_profile.py --model PATH_TO_CHECKPOINT [options]

Usage (noise sweep):
    python trajectory_profile.py \\
        --mlp-template "checkpoints/MLP-seed-{seed}_10000000_steps.zip" \\
        --rnn-template "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \\
        --seeds 1 2 3 4 5 \\
        --noise-levels 0.0 0.05 0.10 0.15 0.20 0.25 0.30

Options:
    --model         Path to a single SB3/RecurrentPPO checkpoint
    --episodes      Episodes per direction (default: 10)
    --steps         Max steps per episode (default: 16)
    --save-dir      Output folder (default: figures_trajectory)
    --no-display    Skip plt.show() — useful for headless runs
    --substep       Record palm XYZ after every MuJoCo integration step (~2 ms)
    --view          Projection plane: xy, xz, or yz (default: xy)
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection

import myosuite  # registers MyoSuite envs
import gym

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LABELS = ["Right", "Up-right", "Up", "Up-left", "Left", "Down-left", "Down", "Down-right"]

_VIEW_AXES = {
    "xy": (0, 1, "X (m)", "Y (m)"),
    "xz": (0, 2, "X (m)", "Z (m)"),
    "yz": (1, 2, "Y (m)", "Z (m)"),
}


def discover_unique_targets(env, want=8, max_trials=5000, atol=1e-4):
    unique = []
    for _ in range(max_trials):
        env.reset()
        p = np.copy(env.obs_dict["obj_pos"])
        if not any(np.allclose(p, q, atol=atol) for q in unique):
            unique.append(p)
            if len(unique) == want:
                break
    if len(unique) < want:
        print(f"Warning: only found {len(unique)} unique targets.")
    return unique


def wait_for_target(env, target, atol=1e-4, max_tries=3000):
    for _ in range(max_tries):
        env.reset()
        if np.allclose(env.obs_dict["obj_pos"], target, atol=atol):
            return True
    return False


def order_targets(targets):
    """Sort targets into compass order (right -> up-right -> ... -> down-right)."""
    center = np.mean(np.array(targets)[:, :2], axis=0)
    angles = []
    for i, p in enumerate(targets):
        dx, dy = p[0] - center[0], p[1] - center[1]
        ang = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)
        angles.append((ang, i))
    return [targets[i] for _, i in sorted(angles, key=lambda x: x[0])]


# ---------------------------------------------------------------------------
# Model wrappers — unified predict() interface
# ---------------------------------------------------------------------------

class _SB3Wrapper:
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def predict(self, obs, done=False):
        action, _ = self.model.predict(obs, deterministic=True)
        return action


class _RecurrentWrapper:
    def __init__(self, model):
        self.model = model
        self.state = None
        self.episode_start = np.array([True])

    def reset(self):
        self.state = None
        self.episode_start = np.array([True])

    def predict(self, obs, done=False):
        action, self.state = self.model.predict(
            obs,
            state=self.state,
            episode_start=self.episode_start,
            deterministic=True,
        )
        self.episode_start = np.array([done], dtype=bool)
        return action


def load_model(path, env):
    from stable_baselines3 import PPO
    try:
        from sb3_contrib import RecurrentPPO
        _has_recurrent = True
    except ImportError:
        _has_recurrent = False

    if _has_recurrent:
        try:
            model = RecurrentPPO.load(path, env=env)
            print(f"Loaded RecurrentPPO from {path}")
            return _RecurrentWrapper(model)
        except Exception:
            pass

    model = PPO.load(path, env=env)
    print(f"Loaded PPO from {path}")
    return _SB3Wrapper(model)


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect_condition(env, policy, target, n_episodes, n_steps, substep=False):
    """
    Run n_episodes for the given target position.

    substep=False: sample palm position once per action step (20 ms).
    substep=True:  capture palm position after every MuJoCo integration step (~2 ms).

    Returns:
        all_traj   : list of np.ndarray shape (T, 3) — palm XYZ per sample
        capture_dt : time between samples in seconds
    """
    sim = env.unwrapped.sim
    palm_sid = env.unwrapped.palm_sid
    mujoco_dt = float(sim.model.opt.timestep)
    action_dt = float(env.unwrapped.dt)
    frame_skip = max(1, round(action_dt / mujoco_dt))

    capture_dt = mujoco_dt if substep else action_dt
    all_traj = []

    for _ in range(n_episodes):
        if not wait_for_target(env, target):
            print(f"  Skipping episode — could not match target {np.round(target, 4)}")
            continue

        policy.reset()

        if substep:
            captured_pos = [sim.data.site_xpos[palm_sid].copy()]
            _orig_advance = sim.advance
            _physics = sim.sim

            def _recording_advance(substeps=1, render=False):
                for _ in range(substeps):
                    _physics.step(1)
                    captured_pos.append(sim.data.site_xpos[palm_sid].copy())

        palm_traj = []

        for step in range(n_steps):
            palm_traj.append(np.copy(env.obs_dict["palm_pos"]))
            obs = env.get_obs()
            action = policy.predict(obs, done=False)

            if substep:
                sim.advance = _recording_advance
                _, _, done, _ = env.step(action)
                sim.advance = _orig_advance
            else:
                _, _, done, _ = env.step(action)

            if done:
                while len(palm_traj) < n_steps:
                    palm_traj.append(palm_traj[-1])
                policy.predict(obs, done=True)
                break

        if substep:
            traj = np.array(captured_pos)
            expected = n_steps * frame_skip + 1
            if len(traj) < expected:
                pad = np.tile(traj[-1], (expected - len(traj), 1))
                traj = np.vstack([traj, pad])
            all_traj.append(traj[:expected])
        else:
            traj = np.array(palm_traj)
            all_traj.append(traj)

    return all_traj, capture_dt


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def r2_straightness(traj, target):
    """
    R² between the actual 3-D trajectory and the ideal straight line from
    start to target, parameterized linearly by time.

    R² = 1 - SS_res / SS_tot
      SS_res = sum_k ||traj[k] - p_ideal(k/(T-1))||²
      SS_tot = sum_k ||traj[k] - mean(traj)||²

    Returns 1.0 for a perfectly straight reach; lower values indicate
    greater deviation from the ideal line.
    """
    T = len(traj)
    if T < 2:
        return 1.0
    t_k = np.linspace(0, 1, T)[:, None]          # (T, 1)
    ideal = traj[0] + t_k * (target - traj[0])   # (T, 3)
    ss_res = float(np.sum((traj - ideal) ** 2))
    ss_tot = float(np.sum((traj - traj.mean(axis=0)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0


def compute_traj_stats(all_traj, target=None):
    """
    Compute mean trajectory, std, path straightness (chord/arc), endpoint
    positions, and (optionally) per-episode R² straightness scores.

    Returns:
        mean         : np.ndarray (T, 3)
        std          : np.ndarray (T, 3)
        straightness : np.ndarray (E,) — chord/arc ratio per episode
        ep_end_pos   : np.ndarray (E, 3) — final palm position per episode
        r2_scores    : np.ndarray (E,) — R² vs ideal line (None if target not given)
    """
    min_len = min(len(t) for t in all_traj)
    arr = np.array([t[:min_len] for t in all_traj])  # (E, T, 3)

    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)

    straightness = []
    r2_scores = []
    for traj in arr:
        chord = float(np.linalg.norm(traj[-1] - traj[0]))
        arc = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
        straightness.append(chord / arc if arc > 1e-6 else 1.0)
        if target is not None:
            r2_scores.append(r2_straightness(traj, np.asarray(target)))

    ep_end_pos = arr[:, -1, :]

    return mean, std, np.array(straightness), ep_end_pos, \
           (np.array(r2_scores) if r2_scores else None)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_direction(all_traj, mean, std, target, label, r2=None,
                   save_path=None, show=True, view="xy"):
    """
    Mean trajectory as a viridis LineCollection (time-colored),
    +-1 SD band as a symmetric envelope, individual episodes in gray.
    r2: mean R² value across episodes — displayed as a text box if provided.
    """
    fig, ax = plt.subplots(figsize=(5, 5))

    a, b, xlabel, ylabel = _VIEW_AXES[view]

    # Individual episode paths (background, low opacity)
    min_len = min(len(t) for t in all_traj)
    for traj in all_traj:
        t = traj[:min_len]
        ax.plot(t[:, a], t[:, b], color="gray", alpha=0.15, linewidth=0.8)

    # Mean trajectory as a time-colored LineCollection (viridis)
    T = mean.shape[0]
    points = np.stack([mean[:, a], mean[:, b]], axis=1)  # (T, 2)
    segments = np.stack([points[:-1], points[1:]], axis=1)  # (T-1, 2, 2)
    t_norm = np.linspace(0, 1, T - 1)
    lc = LineCollection(segments, cmap="viridis", norm=plt.Normalize(0, 1),
                        linewidth=2.5, zorder=3)
    lc.set_array(t_norm)
    ax.add_collection(lc)
    plt.colorbar(lc, ax=ax, label="Normalized time")

    # +-1 SD band (scalar half-width = sqrt(sx^2 + sy^2))
    sigma_xy = np.sqrt(std[:, a] ** 2 + std[:, b] ** 2)
    if mean.shape[0] > 1:
        delta = np.gradient(points, axis=0)
        norm_delta = np.linalg.norm(delta, axis=1, keepdims=True)
        norm_delta = np.where(norm_delta < 1e-10, 1.0, norm_delta)
        tangent = delta / norm_delta
        perp = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)

        upper = points + perp * sigma_xy[:, None]
        lower = points - perp * sigma_xy[:, None]

        ax.fill(
            np.concatenate([upper[:, 0], lower[::-1, 0]]),
            np.concatenate([upper[:, 1], lower[::-1, 1]]),
            alpha=0.25, color="steelblue", zorder=2, label="±1 SD",
        )

    # Start / end markers
    ax.plot(mean[0, a], mean[0, b], "o", color="purple", markersize=6, zorder=5, label="Start")
    ax.plot(mean[-1, a], mean[-1, b], "o", color="yellow", markersize=6,
            markeredgecolor="black", markeredgewidth=0.5, zorder=5, label="End (mean)")

    # Target marker
    ax.plot(target[a], target[b], "x", color="red", markersize=10,
            markeredgewidth=2, zorder=6, label="Target")

    # R² annotation
    if r2 is not None:
        ax.text(0.03, 0.97, f"R² = {r2:.3f}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="gray", alpha=0.8))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Trajectory — {label}")
    ax.legend(frameon=False, fontsize=8)
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_all_directions(results, save_dir, show=True, view="xy"):
    """Overlay all 8 mean trajectories on a single axes."""
    fig, ax = plt.subplots(figsize=(6, 6))
    a, b, xlabel, ylabel = _VIEW_AXES[view]
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(results)))

    for res, color in zip(results, colors):
        mean = res["mean"]
        r2 = res.get("mean_r2")
        lbl = f"{res['label']}  R²={r2:.2f}" if r2 is not None else res["label"]
        ax.plot(mean[:, a], mean[:, b], linewidth=2, color=color, label=lbl)
        ax.plot(mean[0, a], mean[0, b], "o", color=color, markersize=4)
        ax.plot(res["target"][a], res["target"][b], "x", color=color,
                markersize=8, markeredgewidth=1.5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title("Trajectories — all directions")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(save_dir, "traj_all_conditions.svg")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved overlay: {path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_noise_overlay(dir_results, model_label, noise, save_path=None, show=True, view="xy"):
    """All-directions overlay for one (model, noise) combination."""
    fig, ax = plt.subplots(figsize=(6, 6))
    a, b, xlabel, ylabel = _VIEW_AXES[view]
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(dir_results)))

    for res, color in zip(dir_results, colors):
        mean = res["mean"]
        ax.plot(mean[:, a], mean[:, b], linewidth=2, color=color, label=res["label"])
        ax.plot(mean[0, a], mean[0, b], "o", color=color, markersize=4)
        ax.plot(res["target"][a], res["target"][b], "+", color=color,
                markersize=10, markeredgewidth=1.5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{model_label} — trajectories  |  noise σ={noise:.2f}")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_model_comparison(mlp_results, rnn_results, noise, save_path=None, show=True, view="xy"):
    """MLP vs RNN side-by-side at a given noise level."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, sharex=True)
    a, b, xlabel, ylabel = _VIEW_AXES[view]
    colors = plt.cm.tab10(np.linspace(0, 0.8, 8))

    for ax, results, title in zip(axes, [mlp_results, rnn_results], ["MLP", "RNN"]):
        for res, color in zip(results, colors):
            mean = res["mean"]
            ax.plot(mean[:, a], mean[:, b], linewidth=2, color=color, label=res["label"])
            ax.plot(mean[0, a], mean[0, b], "o", color=color, markersize=4)
            ax.plot(res["target"][a], res["target"][b], "+", color=color,
                    markersize=10, markeredgewidth=1.5)
        ax.set_title(f"{title}  (σ={noise:.2f})")
        ax.set_xlabel(xlabel)
        ax.set_aspect("equal")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, ncol=2, fontsize=9)

    plt.suptitle(f"MLP vs RNN trajectories — noise σ={noise:.2f}", fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_summary_metrics(summary_data, noise_levels, save_path=None, show=True):
    """
    3-panel summary: endpoint error, path straightness, and R² vs noise, MLP vs RNN.
    summary_data[model_key] = list of
        (mean_err, sem_err, mean_str, sem_str, mean_r2, sem_r2) per noise level.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    styles = {
        "MLP": dict(color="#ff7f0e", marker="s", linestyle="--"),
        "RNN": dict(color="#1f77b4", marker="o", linestyle="-"),
    }

    for model_key, values in summary_data.items():
        if not values:
            continue
        mean_err = np.array([v[0] for v in values])
        sem_err  = np.array([v[1] for v in values])
        mean_str = np.array([v[2] for v in values])
        sem_str  = np.array([v[3] for v in values])
        mean_r2  = np.array([v[4] for v in values])
        sem_r2   = np.array([v[5] for v in values])
        nl = noise_levels[:len(mean_err)]

        s = styles[model_key]
        axes[0].plot(nl, mean_err, label=model_key, **s)
        axes[0].fill_between(nl, mean_err - sem_err, mean_err + sem_err,
                             alpha=0.2, color=s["color"])

        axes[1].plot(nl, mean_str, label=model_key, **s)
        axes[1].fill_between(nl, mean_str - sem_str, mean_str + sem_str,
                             alpha=0.2, color=s["color"])

        axes[2].plot(nl, mean_r2, label=model_key, **s)
        axes[2].fill_between(nl, mean_r2 - sem_r2, mean_r2 + sem_r2,
                             alpha=0.2, color=s["color"])

    axes[0].set_xlabel("Observation noise σ")
    axes[0].set_ylabel("Endpoint error (m)")
    axes[0].set_title("Endpoint error vs noise")
    axes[0].legend(frameon=False)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].set_xticks(noise_levels)

    axes[1].set_xlabel("Observation noise σ")
    axes[1].set_ylabel("Path straightness (chord/arc)")
    axes[1].set_title("Path straightness vs noise")
    axes[1].legend(frameon=False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].set_xticks(noise_levels)
    axes[1].set_ylim(0, 1.05)

    axes[2].set_xlabel("Observation noise σ")
    axes[2].set_ylabel("R² (trajectory vs ideal line)")
    axes[2].set_title("R² straightness vs noise")
    axes[2].legend(frameon=False)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].set_xticks(noise_levels)
    axes[2].set_ylim(None, 1.05)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Noise-sweep helpers
# ---------------------------------------------------------------------------

def set_obs_noise(env, sigma):
    env.unwrapped.obs_noise_std = sigma


# ---------------------------------------------------------------------------
# Main — single model
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Palm trajectory profile for all 8 reach directions.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--model", default=None,
                        help="Path to a single SB3/RecurrentPPO checkpoint")
    parser.add_argument("--mlp-template", default=None,
                        help="Checkpoint path template for MLP, with {seed} placeholder")
    parser.add_argument("--rnn-template", default=None,
                        help="Checkpoint path template for RNN, with {seed} placeholder")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)),
                        help="Seeds to average over (default: 1..10)")
    parser.add_argument("--noise-levels", nargs="+", type=float,
                        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
                        help="Observation noise sigma values to sweep")
    parser.add_argument("--episodes", type=int, default=10,
                        help="Episodes per direction per seed (default: 10)")
    parser.add_argument("--steps", type=int, default=16,
                        help="Max steps per episode (default: 16)")
    parser.add_argument("--save-dir", default="figures_trajectory",
                        help="Output folder")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip plt.show() — useful for headless runs")
    parser.add_argument("--substep", action="store_true",
                        help="Record palm XYZ after every MuJoCo integration step (~2 ms)")
    parser.add_argument("--view", default="xy", choices=["xy", "xz", "yz"],
                        help="Projection plane (default: xy)")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    show = not args.no_display

    env = gym.make("CenterReachOut-v0")

    if args.mlp_template and args.rnn_template:
        noise_sweep(env, args, show)
        env.close()
        return

    if not args.model:
        raise ValueError("Provide --model for single-model mode, or "
                         "--mlp-template and --rnn-template for noise-sweep mode.")

    policy = load_model(args.model, env)

    print("Discovering 8 reach targets...")
    targets = order_targets(discover_unique_targets(env, want=8))

    results = []
    for idx, target in enumerate(targets):
        label = LABELS[idx % len(LABELS)]
        print(f"\n[{idx+1}/8] {label}  target={np.round(target, 4)}")

        all_traj, capture_dt = collect_condition(
            env, policy, target,
            n_episodes=args.episodes,
            n_steps=args.steps,
            substep=args.substep,
        )
        if not all_traj:
            print(f"  No data collected for {label}, skipping.")
            continue

        mean, std, straightness, ep_end_pos, r2_scores = compute_traj_stats(all_traj, target)
        mean_str = float(np.mean(straightness))
        mean_err = float(np.mean(np.linalg.norm(ep_end_pos - target, axis=1)))
        mean_r2  = float(np.mean(r2_scores)) if r2_scores is not None else None
        print(f"  straightness={mean_str:.3f}  endpoint_err={mean_err:.4f} m"
              + (f"  R²={mean_r2:.3f}" if mean_r2 is not None else ""))

        save_path = os.path.join(args.save_dir, f"traj_{idx+1:02d}_{label}.svg")
        plot_direction(all_traj, mean, std, target, label, r2=mean_r2,
                       save_path=save_path, show=show, view=args.view)

        results.append(dict(label=label, target=target, mean=mean, std=std,
                            straightness=straightness, ep_end_pos=ep_end_pos,
                            mean_r2=mean_r2))

    if results:
        plot_all_directions(results, args.save_dir, show=show, view=args.view)

    env.close()
    print("\nDone.")


# ---------------------------------------------------------------------------
# Noise-sweep mode
# ---------------------------------------------------------------------------

def noise_sweep(env, args, show):
    substep = getattr(args, "substep", False)

    print("Discovering 8 reach targets...")
    targets = order_targets(discover_unique_targets(env, want=8))

    print(f"\nLoading policies for seeds {args.seeds} ...")
    policies = {}
    for seed in args.seeds:
        mlp_path = args.mlp_template.format(seed=seed)
        rnn_path = args.rnn_template.format(seed=seed)
        missing = [p for p in (mlp_path, rnn_path) if not os.path.exists(p)]
        if missing:
            print(f"  seed {seed}: missing {missing}, skipping")
            continue
        policies[seed] = {
            "MLP": load_model(mlp_path, env),
            "RNN": load_model(rnn_path, env),
        }
        print(f"  seed {seed}: loaded")

    if not policies:
        raise FileNotFoundError("No valid seed checkpoints found.")

    valid_seeds = list(policies.keys())
    print(f"\nUsing {len(valid_seeds)} seeds: {valid_seeds}\n")

    summary_data = {"MLP": [], "RNN": []}

    for noise in args.noise_levels:
        set_obs_noise(env, noise)
        print(f"=== noise σ={noise:.2f} ===")

        traj_bank = {
            "MLP": {i: [] for i in range(len(targets))},
            "RNN": {i: [] for i in range(len(targets))},
        }

        for seed in valid_seeds:
            for model_key in ("MLP", "RNN"):
                policy = policies[seed][model_key]
                for dir_idx, target in enumerate(targets):
                    trajs, _ = collect_condition(
                        env, policy, target,
                        n_episodes=args.episodes,
                        n_steps=args.steps,
                        substep=substep,
                    )
                    traj_bank[model_key][dir_idx].extend(trajs)
            print(f"  seed {seed} done")

        mlp_dir_results = []
        rnn_dir_results = []

        for model_key, dir_results_list in [("MLP", mlp_dir_results), ("RNN", rnn_dir_results)]:
            all_errs = []
            all_strs = []
            all_r2s  = []

            for dir_idx, target in enumerate(targets):
                label = LABELS[dir_idx % len(LABELS)]
                all_traj = traj_bank[model_key][dir_idx]
                if not all_traj:
                    continue

                mean, std, straightness, ep_end_pos, r2_scores = \
                    compute_traj_stats(all_traj, target)
                ep_err = np.linalg.norm(ep_end_pos - target, axis=1)
                all_errs.extend(ep_err.tolist())
                all_strs.extend(straightness.tolist())
                if r2_scores is not None:
                    all_r2s.extend(r2_scores.tolist())

                dir_results_list.append(dict(label=label, target=target,
                                             mean=mean, std=std))

            noise_tag = f"{noise:.2f}".replace(".", "p")
            fname = f"traj_noise{noise_tag}_{model_key}.svg"
            plot_noise_overlay(
                dir_results_list, model_key, noise,
                save_path=os.path.join(args.save_dir, fname),
                show=show, view=args.view,
            )

            if all_errs:
                arr_err = np.array(all_errs)
                arr_str = np.array(all_strs)
                arr_r2  = np.array(all_r2s) if all_r2s else np.array([0.0])
                n = len(arr_err)
                summary_data[model_key].append((
                    float(np.mean(arr_err)),
                    float(np.std(arr_err, ddof=1) / np.sqrt(n)),
                    float(np.mean(arr_str)),
                    float(np.std(arr_str, ddof=1) / np.sqrt(len(arr_str))),
                    float(np.mean(arr_r2)),
                    float(np.std(arr_r2, ddof=1) / np.sqrt(len(arr_r2))),
                ))

        noise_tag = f"{noise:.2f}".replace(".", "p")
        compare_path = os.path.join(args.save_dir, f"traj_compare_noise{noise_tag}.svg")
        plot_model_comparison(mlp_dir_results, rnn_dir_results, noise,
                              save_path=compare_path, show=show, view=args.view)

    set_obs_noise(env, 0.0)

    summary_path = os.path.join(args.save_dir, "trajectory_summary_vs_noise.svg")
    plot_summary_metrics(summary_data, args.noise_levels,
                         save_path=summary_path, show=show)

    print("\nNoise sweep done.")


if __name__ == "__main__":
    main()
