"""
Orthographic 3D reach figure for all 8 center-out directions.

Usage:
    python plot_3d_ortho.py --model path/to/model --type rnn
    python plot_3d_ortho.py --model path/to/model --type mlp --episodes 5 --elev 30 --azim -45
"""

import argparse
import os
import sys

import gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import register_environment  # noqa: F401 — registers CenterReachOut-v0
except gym.error.Error:
    pass  # already registered via gym entry points


# ── helpers ──────────────────────────────────────────────────────────────────

def discover_unique_targets(env, want=8, max_trials=5000, atol=1e-4):
    uniq = []
    for _ in range(max_trials):
        env.reset()
        p = np.copy(env.obs_dict["obj_pos"])
        if not any(np.allclose(p, q, atol=atol) for q in uniq):
            uniq.append(p)
            if len(uniq) == want:
                break
    if len(uniq) < want:
        print(f"Warning: only found {len(uniq)} unique targets.")
    return uniq


def wait_for_target(env, target, atol=1e-3, max_tries=3000):
    for _ in range(max_tries):
        env.reset()
        if np.allclose(env.obs_dict["obj_pos"], target, atol=atol):
            return True
    return False


def rollout_mlp(env, model, steps):
    traj = []
    for _ in range(steps):
        o = env.get_obs()
        action, _ = model.predict(o, deterministic=True)
        traj.append(np.copy(env.sim.data.site_xpos[env.palm_sid]))
        _, _, done, _ = env.step(action)
        if done:
            break
    return np.array(traj)


def rollout_rnn(env, model, steps):
    lstm_states = None
    episode_start = np.array([True])
    traj = []
    for _ in range(steps):
        o = env.get_obs()
        action, lstm_states = model.predict(
            o, state=lstm_states, episode_start=episode_start, deterministic=True
        )
        traj.append(np.copy(env.sim.data.site_xpos[env.palm_sid]))
        _, _, done, _ = env.step(action)
        episode_start = np.array([done], dtype=bool)
        if done:
            break
    return np.array(traj)


# ── data collection ───────────────────────────────────────────────────────────

def collect_all_conditions(env, model, model_type, episodes_per_cond, steps):
    targets = discover_unique_targets(env, want=8)
    center = np.mean(np.array(targets)[:, :2], axis=0)
    angles = [(( np.arctan2(p[1] - center[1], p[0] - center[0]) + 2 * np.pi) % (2 * np.pi), i)
              for i, p in enumerate(targets)]
    targets_ordered = [targets[i] for _, i in sorted(angles)]
    labels = ["Right", "Up-right", "Up", "Up-left", "Left", "Down-left", "Down", "Down-right"]

    cond_results = []
    rollout = rollout_rnn if model_type == "rnn" else rollout_mlp

    for idx, target in enumerate(targets_ordered):
        trajs = []
        for ep in range(episodes_per_cond):
            if not wait_for_target(env, target):
                print(f"  Could not match target {labels[idx]} on episode {ep+1}, skipping.")
                continue
            tr = rollout(env, model, steps)
            trajs.append(tr)
            print(f"  [{labels[idx]}] ep {ep+1}/{episodes_per_cond} — {len(tr)} steps")

        if trajs:
            cond_results.append(dict(label=labels[idx], target=target, all_traj=trajs))

    return cond_results


# ── figure ────────────────────────────────────────────────────────────────────

def plot_ortho_3d(cond_results, out_dir, model_name, elev, azim,
                  r_target=0.02, shadow_alpha=0.12, line_width=3.5):
    all_z = np.concatenate([tr[:, 2] for res in cond_results for tr in res["all_traj"]])
    shadow_z = all_z.min() - 0.005

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.grid(False)
    ax.set_axis_off()

    for res in cond_results:
        for tr in res["all_traj"]:
            ax.plot(tr[:, 0], tr[:, 1], tr[:, 2],
                    color="black", linewidth=line_width, zorder=3)
            ax.plot(tr[:, 0], tr[:, 1], np.full(len(tr), shadow_z),
                    color="black", linewidth=1.2, alpha=shadow_alpha, zorder=1)

        t = res["target"]
        ax.scatter(t[0], t[1], t[2], marker="X", s=100, color="black", zorder=4)

        theta = np.linspace(0, 2 * np.pi, 200)
        cx = t[0] + r_target * np.cos(theta)
        cy = t[1] + r_target * np.sin(theta)
        cz = np.full_like(theta, t[2])
        ax.plot(cx, cy, cz, linestyle="--", color="black", linewidth=1.5, zorder=3)
        ax.plot(cx, cy, np.full_like(theta, shadow_z),
                linestyle="--", color="black", linewidth=0.8, alpha=shadow_alpha, zorder=1)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"traj_3d_ortho-{model_name}")
    fig.savefig(stem + ".svg", dpi=300, bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    print(f"Saved {stem}.svg / .png")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Path to SB3 checkpoint (no .zip extension needed)")
    parser.add_argument("--type", dest="model_type", choices=["mlp", "rnn"], default="rnn",
                        help="Policy architecture (default: rnn)")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Episodes per reach direction (default: 1)")
    parser.add_argument("--steps", type=int, default=16,
                        help="Max steps per episode (default: 16)")
    parser.add_argument("--elev", type=float, default=20,
                        help="3D view elevation in degrees (default: 20)")
    parser.add_argument("--azim", type=float, default=-50,
                        help="3D view azimuth in degrees (default: -50)")
    parser.add_argument("--out", default="figures_all_conditions",
                        help="Output directory (default: figures_all_conditions)")
    parser.add_argument("--name", default=None,
                        help="Label used in output filename (defaults to model basename)")
    args = parser.parse_args()

    model_name = args.name or os.path.splitext(os.path.basename(args.model))[0]

    print(f"Loading {args.model_type.upper()} model from {args.model} ...")
    if args.model_type == "rnn":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(args.model)
    else:
        from stable_baselines3 import PPO
        model = PPO.load(args.model)

    env = gym.make("CenterReachOut-v0")
    model.set_env(env)

    print(f"Collecting trajectories ({args.episodes} ep × 8 directions) ...")
    cond_results = collect_all_conditions(
        env, model, args.model_type, args.episodes, args.steps
    )
    env.close()

    print("Rendering orthographic 3D figure ...")
    plot_ortho_3d(cond_results, args.out, model_name, args.elev, args.azim)


if __name__ == "__main__":
    main()
