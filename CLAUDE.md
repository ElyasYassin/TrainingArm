# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

**Python 3.8.18** is required (locked for MyoSuite compatibility).

```bash
conda env create -f environment.yml
pip install git+https://github.com/ElyasYassin/AlBornoLab-myosuite.git
pip install git+https://github.com/aravindr93/mjrl.git@pvr_beta_1vk
```

The `myosuite` dependency is a **custom fork** — do not replace with the upstream PyPI package.

## Training

All training scripts live in `scripts/`. The environment must be registered before use — either by importing `register_environment.py` or by the training script itself.

**MJRL (Natural Policy Gradient):**
```bash
cd scripts && python mjrl_training.py --seed 42
# Outputs: logs/seed_42/, policies/seed_42/
```

**Stable Baselines 3 (PPO/SAC/RecurrentPPO):**
```bash
cd scripts && jupyter lab sb3_training.ipynb
# Or run the standalone script: python sb3_training.py
```

**Ray RLlib:**
```bash
cd scripts && python Raytraining.py
```

**Policy evaluation / visualization:**
```bash
jupyter lab scripts/load_policy.ipynb
```

**TensorBoard (SB3 logs):**
```bash
tensorboard --logdir=scripts/logs
```

## Research Context

This repo supports the paper *"Investigating Rotational Dynamics in Motor Control: The Interplay of Sensory Feedback and Neural Intrinsic Connectivity"* (Elyas Larfi, Mazen Al Borno — CU Denver).

**Core question:** Do rotational dynamics in M1 during reaching arise from intrinsic recurrent connections, sensory feedback, or both?

**Approach:** Train MLP and LSTM (RNN) policies via PPO on a center-out reaching task using the MyoSuite MyoArm (63 muscles reduced to 32 by removing intrinsic hand/finger muscles — see Appendix D of the paper). Analyze hidden-layer population activity with jPCA and a custom rotational quality metric.

**Key findings:** Both architectures exhibit rotational dynamics; RNNs produce smoother and more directionally consistent rotations; proprioceptive sensory feedback (joint angles/velocities, fiber lengths/velocities) shows rotational dynamics but muscle activations do not.

**Paper-specified hyperparameters (final models):**

| | MLP | LSTM |
|---|---|---|
| `learning_rate` | 1.92e-4 | 2.03e-4 |
| `ent_coef` | 5.32e-5 | 3.23e-5 |
| `clip_range` | 0.114 | 0.0538 |
| `n_steps` | 512 | 256 |
| `n_epochs` | 20 | 20 |
| `batch_size` | 128 | 256 |
| `net_arch` | [256, 256] | [128, 128] |
| Total timesteps | ~10M | ~10M |

The LSTM uses `MlpLstmPolicy` from `sb3_contrib.RecurrentPPO`. Both use `activation_fn=Tanh`, trained on CPU.

## Architecture

### Gym Environment

The environment is registered as `CenterReachOut-v0` via `register_environment.py`, which maps to `CenterReachOut_v0:ReachEnvV0`. Both `v0` and `v1` define a class named `ReachEnvV0` that inherits from MyoSuite's `BaseV0`.

There are two versions of the environment:
- **`CenterReachOut_v0.py`** — baseline, used for registration and most training scripts
- **`CenterReachOut_v1.py`** — improved variant with EMA jerk smoothing, mean-squared muscle cost, path straightness penalty, and terminal reward; not yet registered

To use v1 in training, update `register_environment.py` to point to `CenterReachOut_v1:ReachEnvV0`.

### Observation & Reward Pipeline

Each step, `get_obs_dict()` does three things in order:
1. Computes current palm velocity via finite difference of position
2. Computes jerk via a 3-step chain (position → velocity → acceleration → jerk) with EMA smoothing (v1 only)
3. Buffers observations in a `collections.deque` and returns a **1-step delayed** copy (simulating sensor latency)

The reward in `get_reward_dict()` uses `self.obs_delayed` (not the live `obs_dict`) for reach error, velocity, and muscle activations — so reward and policy observation are always temporally consistent.

### Target Generation

`generate_target_pose()` cycles round-robin through 8 compass-direction targets (Right, Up-right, Up, Up-left, Left, Down-left, Down, Down-right) at a fixed z-height of 1.062. The index persists across resets, so consecutive episodes always visit different directions.

### Key Parameters

| Parameter | v0 | v1 |
|---|---|---|
| `max_episode_time` | 0.5 s | 0.32 s |
| Jerk normalization | 200 m/s³ threshold | 50² (EMA smoothed) |
| Muscle effort | `np.dot(act, act)` | `np.mean(act²)` |
| Observation noise std | 0.2 (default) | 0 (default) |
| Delay (steps) | 1 | 1 |

### SB3 Training Notebook Structure (`scripts/sb3_training.ipynb`)

Cells are organized as: imports → `RewardComponentsCallback` → env setup → hyperparameter search (Optuna) → MLP training → SAC training → RNN training → checkpoint/save. Only one model block should be run at a time before the training cell.

The `RewardComponentsCallback` logs per-rollout means of `reach`, `jerk`, `act`, and `dense` rewards to TensorBoard. Note: `reward/reach_dist_mean` logs `dist²/10`, not meters.

## Key Files

- `CenterReachOut_v0.py` / `CenterReachOut_v1.py` — environment class
- `register_environment.py` — gym registration (points to v0)
- `scripts/sb3_training.ipynb` — primary SB3 training notebook
- `scripts/mjrl_training.py` — MJRL NPG training script
- `scripts/load_policy.ipynb` — policy evaluation and video rendering
- `scripts/Trajectory_mapping.ipynb` — trajectory and jerk analysis
- `scripts/jPCA_data_collection.ipynb` — population-level neural analysis
