"""
tangling.py
===========
Compute the Russo et al. (2018) trajectory-tangling metric for RNN vs MLP
hidden-state population trajectories across multiple seeds.

Formula (tangleAnalysis.m, Russo et al. Neuron 2018):
    Q(t) = max_{t'} [ ||X_dot(t) - X_dot(t')||^2 / (||X(t) - X(t')||^2 + eps) ]
    eps = alpha * sum(var(X))   # alpha = 0.1, computed after PCA
    Q95 = 95th percentile of Q  (reported scalar per model/seed)

Neural population defined as all hidden units ("neurons that fire"),
read from policy.activations set by the custom get_distribution methods:
    RNN (RecurrentPPO) : activations[0][0].ravel() = LSTM h-state (128-dim)
                         activations[2][0].ravel() = post-FC latent_pi (256-dim)
                         = 384-dim population
    MLP (PPO)          : activations[0][0].ravel() = first FC hidden layer (256-dim)
                         activations[1][0].ravel() = second FC hidden layer (256-dim)
                         = 512-dim population
    (Same activations captured by jPCA_data_collection.ipynb)

Outputs
-------
tangling_comparison.svg      -- boxplot of Q95: RNN vs MLP across seeds
tangling_rnn_vs_mlp.svg      -- per-seed scatter (MLP Q95 vs RNN Q95)
tangling_pca_trajectories.svg -- PC1 vs PC2 state-space trajectories per
                                 reach direction for RNN, MLP, and EMG
tangling_emg_vs_neural.svg   -- per-seed scatter: EMG Q95 vs neural Q95
                                 (RNN and MLP, softenNorm=0 for EMG)

Usage
-----
cd scripts && python tangling.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import myosuite  # noqa: F401  -- registers MyoSuite envs
import gym
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO

# ---------------------------------------------------------------------------
# Configuration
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

NUM_EPISODES       = 100   # episodes per model per seed (tangling)
TRAJ_EPISODES      = 10    # episodes per reach direction for PCA trajectory plots
MAX_TIMESTEPS      = 16
N_DIRECTIONS       = 8     # number of reach directions (round-robin in env)
N_PCA_COMPONENTS   = 8
SOFTEN_NORM_NEURAL = 5.0   # soft normalization for neural data (Russo et al.)
SOFTEN_NORM_EMG    = 0.0   # full normalization for EMG/muscle data
ALPHA_EPS          = 0.1
SAMPLING_RATE      = 0.02  # seconds per environment step

# 8 reach direction labels and colors for trajectory plots
DIRECTION_LABELS = ["R", "UR", "U", "UL", "L", "DL", "D", "DR"]
DIRECTION_COLORS = [
    "#e6194b", "#f58231", "#ffe119", "#3cb44b",
    "#4363d8", "#911eb4", "#42d4f4", "#f032e6",
]

# ---------------------------------------------------------------------------
# Environment / reset helpers
# ---------------------------------------------------------------------------

def _safe_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out[0], out[1]
    return out, {}


# ---------------------------------------------------------------------------
# Activation reading  (uses custom get_distribution on both policy classes)
# ---------------------------------------------------------------------------

def _read_activations(pi, is_recurrent):
    """Read policy.activations written by the custom get_distribution methods.

    RNN  activations layout (RecurrentPPO):
        [0] = lstm_states (h, c tuple)  →  [0][0].ravel() = h-state
        [1] = latent_pi before mlp_extractor (LSTM output, pre-FC)
        [2] = latent_pi after  mlp_extractor.forward_actor (post-FC)
    MLP  activations layout (PPO):
        [0] = first FC hidden layer output  (post-Tanh)
        [1] = second FC hidden layer output (post-Tanh)
    """
    acts = pi.policy.activations
    if is_recurrent:
        h_state = acts[0][0].detach().cpu().numpy().ravel()   # LSTM h
        fc_out  = acts[2][0].detach().cpu().numpy().ravel()   # post-FC
        return np.concatenate([h_state, fc_out], dtype=np.float64)
    else:
        layer0 = acts[0][0].detach().cpu().numpy().ravel()    # first FC layer
        layer1 = acts[1][0].detach().cpu().numpy().ravel()    # second FC layer
        return np.concatenate([layer0, layer1], dtype=np.float64)


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect_hidden_states(pi, env, num_episodes, max_timesteps):
    """Collect hidden-state trajectories over num_episodes episodes.

    Returns
    -------
    episodes   : list of (T_ep, D) float64 arrays
    directions : list of int — reach direction index (0-7) per episode
    """
    is_recurrent = isinstance(pi, RecurrentPPO)
    episodes   = []
    directions = []

    for ep_idx in range(num_episodes):
        lstm_states   = None
        episode_start = np.array([True])
        obs, _        = _safe_reset(env)

        # Record which direction this episode targets (round-robin mod 8)
        directions.append(ep_idx % N_DIRECTIONS)

        ep_states = []
        done      = False

        for _ in range(max_timesteps):
            if is_recurrent:
                action, lstm_states = pi.predict(
                    obs, state=lstm_states,
                    episode_start=episode_start, deterministic=True,
                )
            else:
                action, _ = pi.predict(obs, deterministic=True)

            ep_states.append(_read_activations(pi, is_recurrent))

            step_out = env.step(action)
            if len(step_out) == 5:
                obs, _, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                obs, _, done, _ = step_out

            episode_start = np.array([done])
            if done:
                break

        if len(ep_states) >= 2:
            episodes.append(np.array(ep_states, dtype=np.float64))

    if not episodes:
        raise RuntimeError("No episodes collected — check environment and policy.")

    return episodes, directions


def collect_emg_trajectories(pi, env, num_episodes, max_timesteps):
    """Collect muscle-activation (EMG) trajectories alongside policy rollouts.

    The policy is used only to drive the environment; the neural state is
    ignored. Muscle activations come from env.unwrapped.obs_dict['act'].

    Returns
    -------
    episodes   : list of (T_ep, 33) float64 arrays
    directions : list of int — reach direction index (0-7) per episode
    """
    is_recurrent = isinstance(pi, RecurrentPPO)
    reach_env  = env.unwrapped
    episodes   = []
    directions = []

    for ep_idx in range(num_episodes):
        lstm_states   = None
        episode_start = np.array([True])
        obs, _        = _safe_reset(env)

        directions.append(ep_idx % N_DIRECTIONS)

        ep_states = []
        done      = False

        for _ in range(max_timesteps):
            if is_recurrent:
                action, lstm_states = pi.predict(
                    obs, state=lstm_states,
                    episode_start=episode_start, deterministic=True,
                )
            else:
                action, _ = pi.predict(obs, deterministic=True)

            # Read muscle activations from the live obs_dict
            if hasattr(reach_env, "obs_dict") and "act" in reach_env.obs_dict:
                emg = np.asarray(reach_env.obs_dict["act"], dtype=np.float64).ravel()
                ep_states.append(emg)

            step_out = env.step(action)
            if len(step_out) == 5:
                obs, _, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                obs, _, done, _ = step_out

            episode_start = np.array([done])
            if done:
                break

        if len(ep_states) >= 2:
            episodes.append(np.array(ep_states, dtype=np.float64))

    if not episodes:
        raise RuntimeError("No EMG episodes collected.")

    return episodes, directions


# ---------------------------------------------------------------------------
# Tangling computation  (faithful Python port of tangleAnalysis.m)
# ---------------------------------------------------------------------------

def compute_tangling(episodes, n_pcs=N_PCA_COMPONENTS, soften_norm=SOFTEN_NORM_NEURAL,
                     alpha=ALPHA_EPS, sampling_rate=SAMPLING_RATE):
    """Compute the Russo et al. tangling metric.

    Parameters
    ----------
    episodes      : list of (T_i, D) arrays — one per condition/episode
    n_pcs         : PCA components (default 8)
    soften_norm   : soft-normalization constant (5 for neural; 0 for EMG)
    alpha         : denominator scaling factor
    sampling_rate : seconds per timestep

    Returns
    -------
    Q    : (T_total,) array — per-timepoint tangling
    q95  : float — 95th-percentile of Q
    """
    X_raw     = np.concatenate(episodes, axis=0)
    cond_mask = np.concatenate(
        [np.full(len(ep), i, dtype=np.int32) for i, ep in enumerate(episodes)]
    )

    # Soft normalization + mean center
    ranges = X_raw.max(axis=0) - X_raw.min(axis=0)
    X_norm = X_raw / (ranges + soften_norm)
    X_norm -= X_norm.mean(axis=0)

    # PCA
    n_pcs_actual = min(n_pcs, X_norm.shape[1], X_norm.shape[0] - 1)
    pca = PCA(n_components=n_pcs_actual)
    X   = pca.fit_transform(X_norm)

    # Per-condition derivatives (forward-padded diff / samplingRate)
    X_dot = np.zeros_like(X)
    for c in np.unique(cond_mask):
        idx = np.where(cond_mask == c)[0]
        d   = np.diff(X[idx], axis=0)
        X_dot[idx] = np.vstack([d[[0]], d]) / sampling_rate

    # ε constant
    constant = alpha * float(np.sum(np.var(X, axis=0)))

    # Pairwise tangling — all unique pairs
    T = len(X)
    i_idx, j_idx = np.triu_indices(T, k=1)

    deriv_diff_sq = np.sum((X_dot[i_idx] - X_dot[j_idx]) ** 2, axis=1)
    state_diff_sq = np.sum((X[i_idx]     - X[j_idx])     ** 2, axis=1)
    q_pairs       = deriv_diff_sq / (state_diff_sq + constant)

    Q = np.zeros(T, dtype=np.float64)
    np.maximum.at(Q, i_idx, q_pairs)
    np.maximum.at(Q, j_idx, q_pairs)

    return Q, float(np.percentile(Q, 95))


def _pca2_project(episodes, soften_norm):
    """Soft-normalize, mean-center, and project all episodes to top 2 PCs.

    Returns
    -------
    pca        : fitted PCA object
    X_2d       : (T_total, 2) projected data
    cond_mask  : (T_total,) episode index per timepoint
    """
    X_raw     = np.concatenate(episodes, axis=0)
    cond_mask = np.concatenate(
        [np.full(len(ep), i, dtype=np.int32) for i, ep in enumerate(episodes)]
    )
    ranges = X_raw.max(axis=0) - X_raw.min(axis=0)
    X_norm = X_raw / (ranges + soften_norm)
    X_norm -= X_norm.mean(axis=0)
    pca  = PCA(n_components=2)
    X_2d = pca.fit_transform(X_norm)
    return pca, X_2d, cond_mask


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_boxplots(rnn_q95s, mlp_q95s, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([rnn_q95s, mlp_q95s], labels=["RNN", "MLP"], showmeans=True)
    ax.set_ylabel("Tangling Q₉₅")
    ax.set_title("RNN vs MLP: trajectory tangling (Russo et al. 2018)\n"
                 "Hidden-state population, all seeds")
    ax.grid(True, alpha=0.3)

    if len(rnn_q95s) > 1 and len(mlp_q95s) > 1:
        t_stat, p_val = ttest_ind(rnn_q95s, mlp_q95s, equal_var=False)
        mean_d = float(np.mean(rnn_q95s)) - float(np.mean(mlp_q95s))
        ax.text(0.5, 0.98, f"Welch p = {p_val:.3g}",
                transform=ax.transAxes, ha="center", va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        ax.text(0.5, 0.90, f"mean Δ (RNN−MLP) = {mean_d:.3g}",
                transform=ax.transAxes, ha="center", va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_rnn_vs_mlp_scatter(rnn_q95s, mlp_q95s, seeds, out_path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(mlp_q95s, rnn_q95s, color="#1f77b4", zorder=3)
    for s, x, y in zip(seeds, mlp_q95s, rnn_q95s):
        ax.annotate(str(s), (x, y), textcoords="offset points", xytext=(4, 4),
                    fontsize=8, color="gray")

    all_vals = list(mlp_q95s) + list(rnn_q95s)
    lo, hi   = min(all_vals) * 0.95, max(all_vals) * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, label="RNN = MLP")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("MLP Q₉₅")
    ax.set_ylabel("RNN Q₉₅")
    ax.set_title("Per-seed tangling Q₉₅\n(below diagonal → RNN less tangled)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def _draw_pca_panel(ax, X_2d, directions, soften_norm, title):
    """Draw PC1 vs PC2 mean trajectories, one line per reach direction.

    Parameters
    ----------
    ax          : matplotlib Axes
    X_2d        : (T_total, 2) array — PCA-projected data
    directions  : list of int — reach direction per episode (aligned with episodes)
    soften_norm : used only in title annotation
    title       : subplot title
    """
    # Reconstruct per-episode boundaries from directions list
    # (episodes are stored sequentially in X_2d via cond_mask)
    episode_lengths = []  # will be filled below — not available here directly
    # Recompute episode boundaries from X_2d shape and directions
    # We group by direction index and average the trajectories

    # Collect per-direction per-episode traces
    dir_traces = {d: [] for d in range(N_DIRECTIONS)}

    # X_2d rows are laid out by episode; we need episode boundaries
    # We can't recover them here without the original episodes list.
    # So this function takes pre-grouped data instead — see caller.
    raise NotImplementedError("Use plot_pca_trajectories instead.")


def plot_pca_trajectories(rnn_episodes, rnn_directions,
                          mlp_episodes, mlp_directions,
                          emg_episodes, emg_directions,
                          out_path):
    """Plot PC1 vs PC2 state-space trajectories per reach direction.

    Three subplots: RNN, MLP, EMG.
    Each subplot shows mean trajectory per direction (8 colored lines).
    Visualizes tangling directly: crossing/saddle shapes = high tangling,
    smooth non-crossing orbits = low tangling.

    Parameters
    ----------
    *_episodes  : list of (T_ep, D) arrays (one per episode)
    *_directions: list of int — reach direction (0–7) per episode
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        (rnn_episodes, rnn_directions, SOFTEN_NORM_NEURAL, "RNN hidden state\n(LSTM h + FC)"),
        (mlp_episodes, mlp_directions, SOFTEN_NORM_NEURAL, "MLP hidden state\n(FC layer 1 + 2)"),
        (emg_episodes, emg_directions, SOFTEN_NORM_EMG,    "EMG (muscle activations)"),
    ]

    for ax, (episodes, directions, soften_norm, title) in zip(axes, panels):
        # Project all episodes to PC1-PC2 using this population's own PCA
        _, X_2d, cond_mask = _pca2_project(episodes, soften_norm)

        # Group projected trajectories by reach direction
        dir_traces = {d: [] for d in range(N_DIRECTIONS)}
        for ep_i, direction in enumerate(directions):
            ep_mask = cond_mask == ep_i
            if ep_mask.any():
                dir_traces[direction].append(X_2d[ep_mask])

        # Plot mean trajectory per direction
        for d in range(N_DIRECTIONS):
            traces = dir_traces[d]
            if not traces:
                continue
            # Interpolate to common length before averaging
            max_len = max(t.shape[0] for t in traces)
            resampled = []
            for t in traces:
                if t.shape[0] == max_len:
                    resampled.append(t)
                else:
                    xp  = np.linspace(0, 1, t.shape[0])
                    xnew = np.linspace(0, 1, max_len)
                    resampled.append(np.stack(
                        [np.interp(xnew, xp, t[:, k]) for k in range(2)], axis=1
                    ))
            mean_traj = np.mean(resampled, axis=0)  # (max_len, 2)

            color = DIRECTION_COLORS[d]
            ax.plot(mean_traj[:, 0], mean_traj[:, 1],
                    color=color, linewidth=1.8, label=DIRECTION_LABELS[d])
            # Mark start with a circle, end with an arrow
            ax.scatter(mean_traj[0, 0], mean_traj[0, 1],
                       color=color, s=40, zorder=5)
            ax.annotate("", xy=mean_traj[-1], xytext=mean_traj[-2],
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.4))

        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2, loc="best")
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")

    plt.suptitle("PC1 vs PC2 state-space trajectories per reach direction\n"
                 "(smooth non-crossing = low tangling; crossings/saddles = high tangling)",
                 y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_emg_vs_neural_scatter(emg_q95s, rnn_q95s, mlp_q95s, seeds, out_path):
    """Scatter: EMG Q95 (x) vs neural Q95 (y) for RNN and MLP, per seed.

    Points below the diagonal mean the neural representation is less tangled
    than the muscle commands — the key finding in Russo et al. 2018.
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(emg_q95s, rnn_q95s, color="#1f77b4", marker="o",
               s=60, zorder=3, label="RNN")
    ax.scatter(emg_q95s, mlp_q95s, color="#ff7f0e", marker="s",
               s=60, zorder=3, label="MLP")

    for s, ex, ry, my in zip(seeds, emg_q95s, rnn_q95s, mlp_q95s):
        ax.annotate(str(s), (ex, ry), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color="#1f77b4")
        ax.annotate(str(s), (ex, my), textcoords="offset points",
                    xytext=(4, -8), fontsize=7, color="#ff7f0e")

    all_vals = list(emg_q95s) + list(rnn_q95s) + list(mlp_q95s)
    lo, hi   = min(all_vals) * 0.9, max(all_vals) * 1.1
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, label="Neural = EMG")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    ax.set_xlabel("EMG Q₉₅ (muscle activations)")
    ax.set_ylabel("Neural Q₉₅ (hidden state)")
    ax.set_title("EMG vs Neural tangling (Russo et al. 2018 framework)\n"
                 "Points below diagonal → neural less tangled than muscle commands")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")

    plt.tight_layout()
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Per-seed pipeline helpers
# ---------------------------------------------------------------------------

def _pca2_project(episodes, soften_norm):
    """Soft-normalize, mean-center, and project all episodes to top 2 PCs."""
    X_raw     = np.concatenate(episodes, axis=0)
    cond_mask = np.concatenate(
        [np.full(len(ep), i, dtype=np.int32) for i, ep in enumerate(episodes)]
    )
    ranges = X_raw.max(axis=0) - X_raw.min(axis=0)
    X_norm = X_raw / (ranges + soften_norm)
    X_norm -= X_norm.mean(axis=0)
    pca  = PCA(n_components=min(2, X_norm.shape[1]))
    X_2d = pca.fit_transform(X_norm)
    return pca, X_2d, cond_mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    env       = gym.make("CenterReachOut-v0")
    reach_env = env.unwrapped
    reach_env.obs_noise_std = 0.0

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

    # ── Per-seed tangling + trajectory collection ─────────────────────────
    print("=== Tangling analysis (obs_noise_std=0) ===\n")

    rnn_q95s = []
    mlp_q95s = []
    emg_q95s = []

    # Accumulate trajectory data from first seed for PCA plots
    pca_rnn_episodes = pca_rnn_directions = None
    pca_mlp_episodes = pca_mlp_directions = None
    pca_emg_episodes = pca_emg_directions = None

    for seed in available_seeds:
        print(f"  seed {seed}:")

        # ── Neural hidden states (tangling) ─────────────────────────────
        print("    collecting MLP hidden states ...", flush=True)
        mlp_eps, mlp_dirs = collect_hidden_states(
            policies[seed]["MLP"], env, NUM_EPISODES, MAX_TIMESTEPS
        )
        _, mlp_q95 = compute_tangling(mlp_eps, soften_norm=SOFTEN_NORM_NEURAL)

        print("    collecting RNN hidden states ...", flush=True)
        rnn_eps, rnn_dirs = collect_hidden_states(
            policies[seed]["RNN"], env, NUM_EPISODES, MAX_TIMESTEPS
        )
        _, rnn_q95 = compute_tangling(rnn_eps, soften_norm=SOFTEN_NORM_NEURAL)

        # ── EMG (tangling, softenNorm=0) ─────────────────────────────────
        print("    collecting EMG activations ...", flush=True)
        # Use MLP policy to drive the env (EMG is independent of policy type)
        emg_eps, emg_dirs = collect_emg_trajectories(
            policies[seed]["MLP"], env, NUM_EPISODES, MAX_TIMESTEPS
        )
        _, emg_q95 = compute_tangling(emg_eps, soften_norm=SOFTEN_NORM_EMG)

        rnn_q95s.append(rnn_q95)
        mlp_q95s.append(mlp_q95)
        emg_q95s.append(emg_q95)
        print(f"    RNN Q95={rnn_q95:.4g}  MLP Q95={mlp_q95:.4g}  EMG Q95={emg_q95:.4g}")

        # Save trajectory data from first seed for PCA plots
        if pca_rnn_episodes is None:
            print("    collecting trajectory data for PCA plots ...", flush=True)
            traj_n = TRAJ_EPISODES * N_DIRECTIONS
            pca_rnn_episodes, pca_rnn_directions = collect_hidden_states(
                policies[seed]["RNN"], env, traj_n, MAX_TIMESTEPS
            )
            pca_mlp_episodes, pca_mlp_directions = collect_hidden_states(
                policies[seed]["MLP"], env, traj_n, MAX_TIMESTEPS
            )
            pca_emg_episodes, pca_emg_directions = collect_emg_trajectories(
                policies[seed]["MLP"], env, traj_n, MAX_TIMESTEPS
            )

    rnn_q95s = np.array(rnn_q95s)
    mlp_q95s = np.array(mlp_q95s)
    emg_q95s = np.array(emg_q95s)

    # ── Summary statistics ─────────────────────────────────────────────────
    print("\n=== Summary ===")
    for label, vals in [("RNN", rnn_q95s), ("MLP", mlp_q95s), ("EMG", emg_q95s)]:
        sem = np.std(vals) / np.sqrt(len(vals))
        print(f"  {label} Q95: mean={np.mean(vals):.4g}  SEM={sem:.4g}")

    print(f"  Mean Δ RNN−MLP: {np.mean(rnn_q95s - mlp_q95s):.4g}")
    print(f"  Mean Δ Neural(RNN)−EMG: {np.mean(rnn_q95s - emg_q95s):.4g}")
    print(f"  Mean Δ Neural(MLP)−EMG: {np.mean(mlp_q95s - emg_q95s):.4g}")

    if len(rnn_q95s) > 1:
        t, p = ttest_ind(rnn_q95s, mlp_q95s, equal_var=False)
        print(f"  Welch t-test RNN vs MLP: t={t:.3f}, p={p:.4g}")

    # ── Plots ──────────────────────────────────────────────────────────────
    plot_boxplots(rnn_q95s, mlp_q95s, "tangling_comparison.svg")
    plot_rnn_vs_mlp_scatter(rnn_q95s, mlp_q95s, available_seeds,
                            "tangling_rnn_vs_mlp.svg")
    plot_pca_trajectories(
        pca_rnn_episodes, pca_rnn_directions,
        pca_mlp_episodes, pca_mlp_directions,
        pca_emg_episodes, pca_emg_directions,
        "tangling_pca_trajectories.svg",
    )
    plot_emg_vs_neural_scatter(emg_q95s, rnn_q95s, mlp_q95s, available_seeds,
                               "tangling_emg_vs_neural.svg")

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
