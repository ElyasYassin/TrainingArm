"""
velocity_profile.py — Collect and plot palm speed profiles for all 8 reach directions.

Supports SB3 PPO and sb3_contrib RecurrentPPO checkpoints.

Usage:
    python velocity_profile.py --model PATH_TO_CHECKPOINT [options]

Options:
    --model       Path to SB3/RecurrentPPO checkpoint (.zip)
    --episodes    Episodes per direction (default: 10)
    --steps       Max steps per episode (default: 16)
    --save-dir    Output folder (default: figures_velocity)
    --no-display  Skip plt.show() — useful when running headless
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

import myosuite          # registers MyoSuite envs
import gym

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def discover_unique_targets(env, want=8, max_trials=5000, atol=1e-4):
    unique = []
    for _ in range(max_trials):
        env.reset()
        p = np.copy(env.obs_dict['obj_pos'])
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
        if np.allclose(env.obs_dict['obj_pos'], target, atol=atol):
            return True
    return False


def order_targets(targets):
    """Sort targets into compass order (right → up-right → … → down-right)."""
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
    """Wraps a standard SB3 PPO model."""
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def predict(self, obs, done=False):
        action, _ = self.model.predict(obs, deterministic=True)
        return action


class _RecurrentWrapper:
    """Wraps sb3_contrib RecurrentPPO, managing LSTM state."""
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
    """Auto-detect PPO vs RecurrentPPO and return a unified wrapper."""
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

    substep=False (default): sample palm_vel from obs_dict once per action step (20 ms).
    substep=True:            patch sim.step to capture palm position after every MuJoCo
                             integration step, then finite-difference to get velocity.
                             Resolution = model.opt.timestep (typically 2 ms).

    Returns:
        all_vel    : list of np.ndarray — scalar palm speed; length n_samples+1 per episode
        all_traj   : list of np.ndarray shape (n_steps, 3) — palm XYZ per action step
        capture_dt : time between velocity samples in seconds
    """
    sim      = env.unwrapped.sim
    palm_sid = env.unwrapped.palm_sid
    mujoco_dt = float(sim.model.opt.timestep)          # e.g. 0.002 s
    action_dt = float(env.unwrapped.dt)                # e.g. 0.020 s
    frame_skip = max(1, round(action_dt / mujoco_dt))  # e.g. 10

    capture_dt = mujoco_dt if substep else action_dt

    all_vel, all_traj = [], []

    for _ in range(n_episodes):
        if not wait_for_target(env, target):
            print(f"  Skipping episode — could not match target {np.round(target, 4)}")
            continue

        policy.reset()
        palm_traj = []

        if substep:
            # Capture position at t=0, then after every MuJoCo sub-step.
            # DMSimScene.advance() drives the simulation; patch it to step
            # one MuJoCo timestep at a time via the inner dm_control Physics object.
            captured_pos = [sim.data.site_xpos[palm_sid].copy()]
            _orig_advance = sim.advance
            _physics = sim.sim  # dm_control Physics object

            def _recording_advance(substeps=1, render=False):
                for _ in range(substeps):
                    _physics.step(1)
                    captured_pos.append(sim.data.site_xpos[palm_sid].copy())

        else:
            velocities = [0.0]  # t=0: at rest before any movement

        for step in range(n_steps):
            palm_traj.append(np.copy(env.obs_dict['palm_pos']))

            obs = env.get_obs()
            action = policy.predict(obs, done=False)

            if substep:
                sim.advance = _recording_advance
                _, _, done, _ = env.step(action)
                sim.advance = _orig_advance
            else:
                _, _, done, _ = env.step(action)
                # palm_vel from obs_dict; velocity at t→t+1 is appended after the step
                velocities.append(float(np.linalg.norm(env.obs_dict['palm_vel'])))

            if done:
                while len(palm_traj) < n_steps:
                    palm_traj.append(palm_traj[-1])
                policy.predict(obs, done=True)  # update LSTM episode_start flag
                break

        if substep:
            # Finite-difference captured positions → speed; prepend 0 for t=0
            pos_arr = np.array(captured_pos)
            speed = np.linalg.norm(np.diff(pos_arr, axis=0), axis=1) / mujoco_dt
            velocities = [0.0] + list(speed)
            expected = n_steps * frame_skip + 1
        else:
            expected = n_steps + 1

        while len(velocities) < expected:
            velocities.append(0.0)

        all_vel.append(np.array(velocities[:expected]))
        all_traj.append(np.array(palm_traj))

    return all_vel, all_traj, capture_dt


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _smooth(y, window=7, poly=3):
    """Savitzky-Golay if available, else moving average."""
    try:
        from scipy.signal import savgol_filter
        w = min(window, len(y))
        w = w if w % 2 == 1 else w - 1
        w = max(w, 3)
        return savgol_filter(y, window_length=w, polyorder=min(poly, w - 1))
    except ImportError:
        kernel = np.ones(window) / window
        return np.convolve(y, kernel, mode='same')


def compute_stats(all_vel, smooth=True, step_ms=20.0):
    """
    Optionally smooth each episode, then compute mean ± SEM across episodes.
    Returns (t_ms, mean, sem).

    step_ms: time between consecutive samples in milliseconds (default 20 ms).
             Pass capture_dt * 1000 when using sub-step recording.
    """
    processed = [_smooth(v) if smooth else v for v in all_vel]

    arr  = np.vstack(processed)                                        # (E, T)
    mean = arr.mean(axis=0)
    sem  = arr.std(axis=0, ddof=1) / np.sqrt(max(arr.shape[0], 1))

    t_ms = np.arange(arr.shape[1]) * step_ms
    return t_ms, mean, sem


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_velocity(t_ms, mean, sem, label, save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_ms, mean, linewidth=2.5, color='black', label='mean')
    ax.fill_between(t_ms, mean - sem, mean + sem, alpha=0.25, color='black', label='±1 SEM')

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Palm speed (m/s)")
    ax.set_title(f"Velocity profile — {label}  (n={len(mean)})")
    ax.legend(frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(100))
    ax.xaxis.set_minor_locator(mtick.MultipleLocator(20))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_all_conditions(results, save_dir, show=True):
    """Overlay all 8 directions on a single axes."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(results)))

    for res, color in zip(results, colors):
        t, mean, sem = res['t_ms'], res['mean'], res['sem']
        ax.plot(t, mean, linewidth=2, color=color, label=res['label'])
        ax.fill_between(t, mean - sem, mean + sem, alpha=0.15, color=color)

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Palm speed (m/s)")
    ax.set_title("Velocity profiles — all directions")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(100))
    ax.xaxis.set_minor_locator(mtick.MultipleLocator(20))

    plt.tight_layout()
    path = os.path.join(save_dir, "velocity_all_conditions.svg")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"Saved overlay: {path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Noise sweep helpers
# ---------------------------------------------------------------------------

def set_obs_noise(env, sigma):
    """Set observation noise on the unwrapped MyoSuite env."""
    env.unwrapped.obs_noise_std = sigma


def plot_noise_velocity(results, model_label, noise, save_path=None, show=True):
    """
    All-directions overlay for one (model, noise) combination.
    results: list of dicts with keys label, t_ms, mean, sem
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(results)))

    for res, color in zip(results, colors):
        t, mean, sem = res['t_ms'], res['mean'], res['sem']
        ax.plot(t, mean, linewidth=2, color=color, label=res['label'])
        ax.fill_between(t, mean - sem, mean + sem, alpha=0.15, color=color)

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Palm speed (m/s)")
    ax.set_title(f"{model_label} — velocity profiles  |  noise σ={noise:.2f}  (avg over seeds)")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(100))
    ax.xaxis.set_minor_locator(mtick.MultipleLocator(20))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_peak_speed_vs_noise(peak_data, noise_levels, save_path=None, show=True):
    """
    Summary figure: mean peak speed vs noise level for MLP and RNN,
    averaged across seeds and directions.
    peak_data: dict model_key -> list of (mean_peak, sem_peak) per noise level
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    styles = {
        'MLP': dict(color='#ff7f0e', marker='s', linestyle='--'),
        'RNN': dict(color='#1f77b4', marker='o', linestyle='-'),
    }
    for model_key, values in peak_data.items():
        means = np.array([v[0] for v in values])
        sems  = np.array([v[1] for v in values])
        ax.plot(noise_levels, means, label=model_key, **styles[model_key])
        ax.fill_between(noise_levels, means - sems, means + sems,
                        alpha=0.2, color=styles[model_key]['color'])

    ax.set_xlabel("Observation noise σ")
    ax.set_ylabel("Mean peak palm speed (m/s)")
    ax.set_title("Peak speed degradation across noise levels")
    ax.legend(frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xticks(noise_levels)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main — single model
# ---------------------------------------------------------------------------

LABELS = ["Right", "Up-right", "Up", "Up-left", "Left", "Down-left", "Down", "Down-right"]


def main():
    parser = argparse.ArgumentParser(
        description="Palm velocity profile for all 8 reach directions.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # Single-model mode
    parser.add_argument('--model', default=None,
                        help='Path to a single SB3/RecurrentPPO checkpoint')

    # Noise-sweep mode
    parser.add_argument('--mlp-template', default=None,
                        help='Checkpoint path template for MLP, with {seed} placeholder\n'
                             'e.g. "checkpoints/MLP-seed-{seed}_10000000_steps.zip"')
    parser.add_argument('--rnn-template', default=None,
                        help='Checkpoint path template for RNN, with {seed} placeholder')
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=list(range(1, 11)),
                        help='Seeds to average over (default: 1..10)')
    parser.add_argument('--noise-levels', nargs='+', type=float,
                        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
                        help='Observation noise sigma values to sweep')

    # Shared
    parser.add_argument('--episodes', type=int, default=10,
                        help='Episodes per direction per seed (default: 10)')
    parser.add_argument('--steps',    type=int, default=16,
                        help='Max steps per episode (default: 16)')
    parser.add_argument('--save-dir', default='figures_velocity',
                        help='Output folder')
    parser.add_argument('--no-display', action='store_true',
                        help='Skip plt.show() — useful for headless runs')
    parser.add_argument('--raw', action='store_true',
                        help='Plot raw velocity (no Savitzky-Golay smoothing)')
    parser.add_argument('--substep', action='store_true',
                        help='Capture palm position after every MuJoCo integration step\n'
                             '(typically 2 ms) instead of every action step (20 ms)')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    show = not args.no_display

    env = gym.make('CenterReachOut-v0')

    # ── Noise-sweep mode ────────────────────────────────────────────────────
    if args.mlp_template and args.rnn_template:
        noise_sweep(env, args, show, smooth=not args.raw)
        env.close()
        return

    # ── Single-model mode ───────────────────────────────────────────────────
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

        all_vel, all_traj, capture_dt = collect_condition(
            env, policy, target,
            n_episodes=args.episodes,
            n_steps=args.steps,
            substep=args.substep,
        )
        if not all_vel:
            print(f"  No data collected for {label}, skipping.")
            continue

        t_ms, mean, sem = compute_stats(all_vel, smooth=not args.raw,
                                        step_ms=capture_dt * 1000)
        save_path = os.path.join(args.save_dir, f"vel_{idx+1:02d}_{label}.svg")
        plot_velocity(t_ms, mean, sem, label, save_path=save_path, show=show)

        results.append(dict(label=label, target=target, t_ms=t_ms, mean=mean, sem=sem,
                            all_vel=all_vel, all_traj=all_traj))

    if results:
        plot_all_conditions(results, args.save_dir, show=show)

    env.close()
    print("\nDone.")


# ---------------------------------------------------------------------------
# Noise-sweep mode
# ---------------------------------------------------------------------------

def noise_sweep(env, args, show, smooth=True):
    """
    For each noise level × {MLP, RNN}:
      - collect velocity profiles from all seeds
      - average across seeds
      - save one overlay figure (all 8 directions) per (noise, model)
    Also saves a peak-speed-vs-noise summary figure.
    """
    substep = getattr(args, 'substep', False)
    mujoco_dt = float(env.unwrapped.sim.model.opt.timestep)
    action_dt = float(env.unwrapped.dt)
    capture_dt = mujoco_dt if substep else action_dt
    step_ms = capture_dt * 1000

    print("Discovering 8 reach targets...")
    targets = order_targets(discover_unique_targets(env, want=8))

    # Load all policies once to avoid reloading per noise level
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
            'MLP': load_model(mlp_path, env),
            'RNN': load_model(rnn_path, env),
        }
        print(f"  seed {seed}: loaded")

    if not policies:
        raise FileNotFoundError("No valid seed checkpoints found.")

    valid_seeds = list(policies.keys())
    print(f"\nUsing {len(valid_seeds)} seeds: {valid_seeds}\n")

    # peak_data[model_key] -> list of (mean_peak, sem_peak), one entry per noise level
    peak_data = {'MLP': [], 'RNN': []}

    for noise in args.noise_levels:
        set_obs_noise(env, noise)
        print(f"=== noise σ={noise:.2f} ===")

        # vel_bank[model_key][dir_idx] = list of velocity arrays across all seeds × episodes
        vel_bank = {
            'MLP': {i: [] for i in range(len(targets))},
            'RNN': {i: [] for i in range(len(targets))},
        }

        for seed in valid_seeds:
            for model_key in ('MLP', 'RNN'):
                policy = policies[seed][model_key]
                for dir_idx, target in enumerate(targets):
                    all_vel, _, _ = collect_condition(
                        env, policy, target,
                        n_episodes=args.episodes,
                        n_steps=args.steps,
                        substep=substep,
                    )
                    vel_bank[model_key][dir_idx].extend(all_vel)
            print(f"  seed {seed} done")

        # Compute stats and plot for each (noise, model)
        for model_key in ('MLP', 'RNN'):
            dir_results = []
            all_peaks = []

            for dir_idx, target in enumerate(targets):
                label = LABELS[dir_idx % len(LABELS)]
                all_vel = vel_bank[model_key][dir_idx]
                if not all_vel:
                    continue

                t_ms, mean, sem = compute_stats(all_vel, smooth=smooth, step_ms=step_ms)
                dir_results.append(dict(label=label, t_ms=t_ms, mean=mean, sem=sem))
                all_peaks.append(float(np.max(mean)))

            # One overlay figure per (noise, model)
            fname = f"vel_noise{noise:.2f}_{model_key}.svg".replace('.', 'p', 1)
            save_path = os.path.join(args.save_dir, fname)
            plot_noise_velocity(dir_results, model_key, noise,
                                save_path=save_path, show=show)

            # Aggregate peak speed across directions for the summary plot
            if all_peaks:
                peak_arr = np.array(all_peaks)
                peak_data[model_key].append((float(np.mean(peak_arr)),
                                             float(np.std(peak_arr) / np.sqrt(len(peak_arr)))))

    # Restore zero noise
    set_obs_noise(env, 0.0)

    # Summary: peak speed vs noise
    summary_path = os.path.join(args.save_dir, "peak_speed_vs_noise.svg")
    plot_peak_speed_vs_noise(peak_data, args.noise_levels,
                             save_path=summary_path, show=show)

    print("\nNoise sweep done.")


if __name__ == '__main__':
    main()
