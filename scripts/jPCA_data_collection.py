"""
jPCA_data_collection.py — Collect neural, muscle, and kinematic data for jPCA analysis.

Supports SB3 PPO and sb3_contrib RecurrentPPO checkpoints.

Usage — single model:
    python jPCA_data_collection.py --model PATH --model-type RNN --seed 1

Usage — all seeds × {MLP, RNN}:
    python jPCA_data_collection.py \\
        --mlp-template "checkpoints/MLP-seed-{seed}_10000000_steps.zip" \\
        --rnn-template "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \\
        --seeds 1 2 3 4 5 6 7 8 9 10

Options:
    --model           Path to a single checkpoint (.zip)
    --model-type      RNN or MLP (used for output naming in single-model mode)
    --seed            Seed number (used for output naming in single-model mode)
    --mlp-template    Checkpoint path template for MLP, with {seed} placeholder
    --rnn-template    Checkpoint path template for RNN, with {seed} placeholder
    --seeds           Seeds to iterate over (default: 1..10)
    --output-dir      Directory for .mat output files (default: ./jPCAData)
    --num-samples     Episodes averaged per condition (default: 30)
    --steps           Action steps per episode (default: 13)
    --target-conds    Unique reach directions to collect (default: 8)
    --timesteps       Override timestep count in output filename
                      (default: extracted from checkpoint path via _N_steps pattern)
"""

import argparse
import os
import re
import numpy as np
import scipy.io

import myosuite  # noqa: F401 — registers CenterReachOut-v0 and other MyoSuite envs
import gym


# ---------------------------------------------------------------------------
# Model loading — unified predict() interface
# ---------------------------------------------------------------------------

class _SB3Wrapper:
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def predict(self, obs, lstm_states=None, episode_start=None):
        action, _ = self.model.predict(obs, deterministic=True)
        return action, None


class _RecurrentWrapper:
    def __init__(self, model):
        self.model = model
        self.state = None
        self.episode_start = np.array([True])

    def reset(self):
        self.state = None
        self.episode_start = np.array([True])

    def predict(self, obs, lstm_states=None, episode_start=None):
        ep_start = episode_start if episode_start is not None else self.episode_start
        action, self.state = self.model.predict(
            obs, state=self.state, episode_start=ep_start, deterministic=True
        )
        return action, self.state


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
            print(f"  Loaded RecurrentPPO from {path}")
            return _RecurrentWrapper(model)
        except Exception:
            pass

    model = PPO.load(path, env=env)
    print(f"  Loaded PPO from {path}")
    return _SB3Wrapper(model)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _condition_key(env):
    obj = env.obs_dict['obj_pos']
    return (round(float(obj[0]), 4), round(float(obj[1]), 4))


def _get_neural(policy_wrapper):
    """Extract hidden-layer activations from the underlying SB3 policy."""
    try:
        model = policy_wrapper.model
        act0 = model.policy.activations[0][0].detach().cpu().numpy().ravel()
        act1 = model.policy.activations[1][0].detach().cpu().numpy().ravel()
        return np.concatenate([act0, act1])
    except Exception:
        return np.zeros(512)


def _extract_timesteps(path):
    """Extract timestep count from checkpoint filename (e.g. ..._10000000_steps.zip)."""
    m = re.search(r'_(\d+)_steps', path)
    return int(m.group(1)) if m else 0


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect_data(policy_wrapper, env, num_samples=30, steps=13, target_conditions=8):
    """
    Run num_samples repeats, each collecting one episode per unique condition.
    Returns 7 dicts keyed by condition tuple, ready for average_data().
    """
    Total = {k: [] for k in (
        'neural', 'muscle', 'kinematics', 'fiber', 'fiberlength', 'fibervelocity', 'joint'
    )}

    for _ in range(num_samples):
        sample = {k: {} for k in Total}
        conditions_seen = set()

        for _ in range(target_conditions * 5):  # max attempts
            if len(conditions_seen) >= target_conditions:
                break

            env.reset()
            ckey = _condition_key(env)
            if ckey in conditions_seen:
                continue
            conditions_seen.add(ckey)

            for k in sample:
                sample[k][ckey] = []

            policy_wrapper.reset()
            lstm_states = None
            episode_start = np.array([True])

            for _ in range(steps):
                obs = env.get_obs()
                action, lstm_states = policy_wrapper.predict(
                    obs, lstm_states=lstm_states, episode_start=episode_start
                )

                sample['neural'][ckey].append(_get_neural(policy_wrapper))
                sample['muscle'][ckey].append(env.obs_dict['act'].copy())

                qpos = env.obs_dict['hand_qpos'].copy()
                qvel = env.obs_dict['hand_qvel'].copy()
                flen = env.sim.data.actuator_length[:].copy()
                fvel = env.sim.data.actuator_velocity[:].copy()
                mact = env.obs_dict['act'].copy()

                sample['kinematics'][ckey].append(np.concatenate([qpos, qvel, flen, fvel, mact]))
                sample['joint'][ckey].append(np.concatenate([qpos, qvel]))
                sample['fiber'][ckey].append(np.concatenate([flen, fvel]))
                sample['fiberlength'][ckey].append(flen)
                sample['fibervelocity'][ckey].append(fvel)

                obs, _, done, _ = env.step(action)
                episode_start = np.array([done], dtype=bool)

            for k in sample:
                sample[k][ckey] = np.array(sample[k][ckey])

        for k in Total:
            Total[k].append(sample[k])

    return Total


# ---------------------------------------------------------------------------
# Averaging
# ---------------------------------------------------------------------------

def average_data(total_list):
    """
    Average a list of per-sample dicts across samples.
    Returns a single dict keyed by sequential integers 0..N-1.
    """
    averaged = {}
    for sample in total_list:
        for ckey, arr in sample.items():
            averaged.setdefault(ckey, []).append(np.array(arr))
    for ckey in averaged:
        averaged[ckey] = np.mean(averaged[ckey], axis=0)
    sorted_keys = sorted(averaged)
    return {i: averaged[k] for i, k in enumerate(sorted_keys)}


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_data(data_by_type, output_base, steps, num_conditions=8):
    """
    Save all 7 data types to separate .mat files.
    data_by_type: dict mapping type name -> averaged data dict (int keys 0..7).
    """
    times = np.arange(0, steps * 0.02, 0.02).reshape(-1, 1)
    dtype = [('A', 'O'), ('times', 'O')]

    suffix_map = {
        'neural':       '',
        'muscle':       '_muscle',
        'kinematics':   '_kinematics',
        'fiber':        '_fiber',
        'fiberlength':  '_fiberlength',
        'fibervelocity': '_fibervelocity',
        'joint':        '_joint',
    }

    os.makedirs(os.path.dirname(output_base) or '.', exist_ok=True)

    for key, suffix in suffix_map.items():
        d = data_by_type[key]
        struct = np.empty((num_conditions,), dtype=dtype)
        for n in range(num_conditions):
            struct['A'][n]     = d.get(n, np.zeros((steps, 1)))
            struct['times'][n] = times
        path = f'{output_base}{suffix}.mat'
        scipy.io.savemat(path, {'Data': struct})

    print(f"  Saved {output_base}[...].mat")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_one(checkpoint_path, model_type, seed, timesteps, output_dir,
            num_samples, steps, target_conditions):
    """Full pipeline for one (checkpoint, model_type, seed)."""
    print(f"\n{'='*60}")
    print(f"  {model_type}  seed={seed}  →  {checkpoint_path}")
    print(f"{'='*60}")

    env = gym.make('CenterReachOut-v0')
    try:
        policy = load_model(checkpoint_path, env)

        print(f"  Collecting data ({num_samples} samples, {steps} steps, "
              f"{target_conditions} conditions)...")
        total = collect_data(policy, env,
                             num_samples=num_samples,
                             steps=steps,
                             target_conditions=target_conditions)

        print("  Averaging...")
        averaged = {k: average_data(total[k]) for k in total}

        output_base = os.path.join(
            output_dir, f'Progression-{model_type}-{timesteps}-seed-{seed}'
        )
        save_data(averaged, output_base, steps=steps, num_conditions=target_conditions)

    except Exception as e:
        import traceback
        print(f"  Error: {e}")
        traceback.print_exc()
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Collect jPCA data from SB3/RecurrentPPO checkpoints.",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Single-model mode
    parser.add_argument('--model', default=None,
                        help='Path to a single checkpoint (.zip)')
    parser.add_argument('--model-type', default='RNN', choices=['RNN', 'MLP'],
                        help='Model architecture (for output filename)')
    parser.add_argument('--seed', type=int, default=1,
                        help='Seed number (for output filename)')

    # Multi-model mode
    parser.add_argument('--mlp-template', default=None,
                        help='Checkpoint path template for MLP, with {seed} placeholder')
    parser.add_argument('--rnn-template', default=None,
                        help='Checkpoint path template for RNN, with {seed} placeholder')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(1, 11)),
                        help='Seeds to iterate over (default: 1..10)')

    # Shared
    parser.add_argument('--output-dir', default='./jPCAData',
                        help='Output directory for .mat files (default: ./jPCAData)')
    parser.add_argument('--num-samples', type=int, default=30,
                        help='Episodes averaged per condition (default: 30)')
    parser.add_argument('--steps', type=int, default=13,
                        help='Action steps per episode (default: 13)')
    parser.add_argument('--target-conds', type=int, default=8,
                        help='Unique reach directions to collect (default: 8)')
    parser.add_argument('--timesteps', type=int, default=None,
                        help='Override timestep count in output filename')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Multi-model mode ─────────────────────────────────────────────────────
    if args.mlp_template or args.rnn_template:
        templates = []
        if args.rnn_template:
            templates.append(('RNN', args.rnn_template))
        if args.mlp_template:
            templates.append(('MLP', args.mlp_template))

        for model_type, template in templates:
            for seed in args.seeds:
                path = template.format(seed=seed)
                if not os.path.exists(path):
                    print(f"  Skipping {path} (not found)")
                    continue
                ts = args.timesteps or _extract_timesteps(path)
                run_one(path, model_type, seed, ts, args.output_dir,
                        args.num_samples, args.steps, args.target_conds)
        print("\nDone.")
        return

    # ── Single-model mode ────────────────────────────────────────────────────
    if not args.model:
        parser.error("Provide --model for single-model mode, or "
                     "--mlp-template / --rnn-template for multi-model mode.")

    ts = args.timesteps or _extract_timesteps(args.model)
    run_one(args.model, args.model_type, args.seed, ts, args.output_dir,
            args.num_samples, args.steps, args.target_conds)
    print("\nDone.")


if __name__ == '__main__':
    main()
