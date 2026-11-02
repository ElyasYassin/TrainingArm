import os
os.environ['MUJOCO_GL'] = 'glfw'        # dm_control accepts this
os.environ['DM_CONTROL_RENDERER'] = 'osmesa'  # fallback for dm_control

import myosuite
import gym
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

# ─── Issues in your current script ───────────────────────────────────────────
# 1. SubprocVecEnv breaks on Windows in Jupyter — using DummyVecEnv instead
# 2. reach_dist formula wrong: reach = -10 * reach_dist² (squared L2), not linear
# 3. r_vel logging key should be 'jerk' not 'vel'
# 4. SAC/PPO/RNN models all share same env variable — confusing, easy to mix up
# 5. device='cpu' hardcoded everywhere despite having a 3090
# 6. Optuna study runs before training — will take days before any real training
# ─────────────────────────────────────────────────────────────────────────────

# ─── Environment ─────────────────────────────────────────────────────────────
env = DummyVecEnv([lambda: gym.make('CenterReachOut-v0') for _ in range(8)])
eval_env = gym.make('CenterReachOut-v0')

# ─── Logging ─────────────────────────────────────────────────────────────────
logdir = os.path.join(os.getcwd(), "logs")
os.makedirs(logdir, exist_ok=True)
new_logger = configure(logdir, ["stdout", "csv", "tensorboard"])
print(f"Logging to {logdir}")

# ─── Callback ────────────────────────────────────────────────────────────────
class RewardComponentsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.reach_dists = []
        self.r_reach = []
        self.r_jerk = []
        self.r_act = []
        self.reward = []

    def _on_step(self):
        for inf in self.locals.get("infos", []):
            rwd = inf.get("rwd_dict", {})
            if not rwd:
                continue
            self.reward.append(float(rwd.get("dense", 0)))
            self.r_reach.append(float(rwd.get("reach", 0)))
            self.r_jerk.append(float(rwd.get("jerk", 0)))   # fixed: was 'vel'
            self.r_act.append(float(rwd.get("act", 0)))
            # Fixed formula: reach = -reach_weight * dist²
            # with weight=10, dist = sqrt(-reach/10)
            reach_val = float(rwd.get("reach", 0))
            self.reach_dists.append(np.sqrt(max(-reach_val / 10.0, 0)))
        return True

    def _on_rollout_end(self):
        if not self.reach_dists:
            return
        self.logger.record("reward/reach_dist_mean", np.mean(self.reach_dists))
        self.logger.record("reward/reach_mean",      np.mean(self.r_reach))
        self.logger.record("reward/jerk_mean",       np.mean(self.r_jerk))
        self.logger.record("reward/act_mean",        np.mean(self.r_act))
        self.logger.record("reward/dense_mean",      np.mean(self.reward))
        self.reach_dists.clear()
        self.r_reach.clear()
        self.r_jerk.clear()
        self.r_act.clear()
        self.reward.clear()

# ─── RNN Training ────────────────────────────────────────────────────────────
checkpoint_dir = './checkpoints/'
os.makedirs(checkpoint_dir, exist_ok=True)

model = RecurrentPPO(
    "MlpLstmPolicy",
    env,
    tensorboard_log=logdir,
    learning_rate=1e-4,
    clip_range=0.1,
    n_epochs=10,
    batch_size=512,
    n_steps=512,
    seed=1,
    device="cuda",          # use your 3090
    policy_kwargs=dict(
        lstm_hidden_size=256,
        net_arch=[dict(pi=[256], vf=[256])],
        activation_fn=torch.nn.Tanh
    ),
    verbose=1,
)
model.set_logger(new_logger)
print(f"Using device: {model.device}")

checkpoint_callback = CheckpointCallback(
    save_freq=50_000,
    save_path=checkpoint_dir,
    name_prefix='RNN-seed-1',
)
log_reward_callback = RewardComponentsCallback()

model.learn(
    total_timesteps=5_000_000,
    callback=[checkpoint_callback, log_reward_callback],
)

model.save('RNN-seed-1-final')
print("Training complete!")
print(f"Run: tensorboard --logdir={logdir}")