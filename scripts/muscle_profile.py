"""
muscle_profile.py
=================
Collect and plot per-muscle activation profiles for all 8 reach directions.

For each of the 32 muscles, a time-series figure shows mean activation ± 1 SEM
across episodes, with all 8 reach directions overlaid as colored lines.
A grid overview and a muscles-×-time heatmap are also produced.

Single model
------------
    python muscle_profile.py --model PATH_TO_CHECKPOINT

Noise sweep — MLP vs RNN across seeds and noise levels
-------------------------------------------------------
    python muscle_profile.py \\
        --mlp-template "checkpoints/MLP-seed-{seed}_10000000_steps.zip" \\
        --rnn-template "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \\
        --seeds 1 2 3 4 5 \\
        --noise-levels 0.0 0.05 0.10 0.15 0.20 0.25 0.30

Options
-------
    --episodes      Episodes per direction [per seed in sweep mode] (default: 10)
    --steps         Max steps per episode (default: 16)
    --save-dir      Output folder (default: figures_muscles)
    --no-display    Skip plt.show() for headless runs
    --substep       Record activations after every MuJoCo integration step
    --sort          Sort muscles by group: shoulder → elbow → wrist (default on)
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

import myosuite          # noqa: F401 — registers MyoSuite envs
import gym

# ---------------------------------------------------------------------------
# Muscle metadata
# The MyoArm has 63 muscles; the 32 used here drop all intrinsic hand/finger
# muscles (see Appendix D of the paper). Names come from myoarm_assets.xml.
# ---------------------------------------------------------------------------

MUSCLE_NAMES = [
    # Shoulder (15)
    "DELT1", "DELT2", "DELT3",
    "SUPSP", "INFSP", "SUBSC",
    "TMIN",  "TMAJ",
    "PECM1", "PECM2", "PECM3",
    "LAT1",  "LAT2",  "LAT3",
    "CORB",
    # Elbow (9)
    "TRIlong", "TRIlat", "TRImed",
    "ANC", "SUP",
    "BIClong", "BICshort",
    "BRA", "BRD",
    # Wrist (8)
    "ECRL", "ECRB", "ECU",
    "FCR",  "FCU",  "PL",
    "PT",   "PQ",
]

MUSCLE_GROUPS = {
    "Shoulder": list(range(0, 15)),
    "Elbow":    list(range(15, 24)),
    "Wrist":    list(range(24, 32)),
}

# One representative muscle per DoF for focused analysis
DOF_MUSCLES = [
    ("DELT1",   "Shoulder flex/ext"),
    ("DELT2",   "Shoulder abd/add"),
    ("INFSP",   "Shoulder rotation"),
    ("BIClong", "Elbow flex/ext"),
    ("FCR",     "Wrist flex/ext"),
]

# Color per reach direction
DIRECTION_LABELS  = ["Right", "Up-right", "Up", "Up-left",
                     "Left",  "Down-left", "Down", "Down-right"]
DIRECTION_COLORS  = plt.cm.tab10(np.linspace(0, 0.8, 8))

# ---------------------------------------------------------------------------
# Helpers — identical to velocity_profile.py
# ---------------------------------------------------------------------------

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
    center = np.mean(np.array(targets)[:, :2], axis=0)
    angles = []
    for i, p in enumerate(targets):
        dx, dy = p[0] - center[0], p[1] - center[1]
        ang = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)
        angles.append((ang, i))
    return [targets[i] for _, i in sorted(angles, key=lambda x: x[0])]


# ---------------------------------------------------------------------------
# Model wrappers — unified predict() interface (identical to velocity_profile.py)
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
            print(f"  Loaded RecurrentPPO from {path}")
            return _RecurrentWrapper(model)
        except Exception:
            pass

    model = PPO.load(path, env=env)
    print(f"  Loaded PPO from {path}")
    return _SB3Wrapper(model)


# ---------------------------------------------------------------------------
# Muscle name resolution — use runtime names if available, else hardcoded list
# ---------------------------------------------------------------------------

def get_muscle_names(env):
    """Return list of muscle name strings, length = sim.model.na."""
    sim = env.unwrapped.sim
    n   = sim.model.na

    # Try dm_control-style access on the inner Physics object
    for obj in [sim, getattr(sim, "sim", None)]:
        if obj is None:
            continue
        model = getattr(obj, "model", None)
        if model is None:
            continue
        # dm_control Physics.model.actuator_names
        try:
            names = list(model.actuator_names)
            if len(names) == n:
                return names
        except Exception:
            pass
        # id2name style
        try:
            names = [model.id2name(i, "actuator") for i in range(n)]
            if all(isinstance(nm, str) and nm for nm in names):
                return names
        except Exception:
            pass

    # Fallback to the hardcoded 32-muscle list
    if n == len(MUSCLE_NAMES):
        return MUSCLE_NAMES
    # Generic fallback
    return [f"m{i:02d}" for i in range(n)]


def filter_to_muscles(dir_results, muscle_names, keep_names):
    """Slice dir_results and muscle_names to only the requested muscles (in keep_names order)."""
    name_to_idx = {n: i for i, n in enumerate(muscle_names)}
    indices = [name_to_idx[n] for n in keep_names if n in name_to_idx]
    filtered_names = [muscle_names[i] for i in indices]
    filtered_results = [
        dict(label=r["label"], target=r["target"],
             mean=r["mean"][:, indices], sem=r["sem"][:, indices])
        for r in dir_results
    ]
    return filtered_results, filtered_names


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect_condition(env, policy, target, n_episodes, n_steps, substep=False):
    """
    Run n_episodes for the given target position.

    Returns
    -------
    all_acts   : list of np.ndarray shape (T, n_muscles)
    capture_dt : seconds per sample
    """
    sim        = env.unwrapped.sim
    palm_sid   = env.unwrapped.palm_sid
    mujoco_dt  = float(sim.model.opt.timestep)
    action_dt  = float(env.unwrapped.dt)
    frame_skip = max(1, round(action_dt / mujoco_dt))
    capture_dt = mujoco_dt if substep else action_dt

    all_acts = []

    for _ in range(n_episodes):
        if not wait_for_target(env, target):
            print(f"  Skipping — could not match target {np.round(target, 4)}")
            continue

        policy.reset()

        if substep:
            captured = [sim.data.act.copy()]
            _orig_advance = sim.advance
            _physics      = sim.sim

            def _recording_advance(substeps=1, render=False):
                for _ in range(substeps):
                    _physics.step(1)
                    captured.append(sim.data.act.copy())
        else:
            activations = []

        done = False
        for _step in range(n_steps):
            if not substep:
                activations.append(sim.data.act.copy())

            obs    = env.get_obs()
            action = policy.predict(obs, done=False)

            if substep:
                sim.advance = _recording_advance
                _, _, done, _ = env.step(action)
                sim.advance   = _orig_advance
            else:
                _, _, done, _ = env.step(action)

            if done:
                if not substep:
                    while len(activations) < n_steps:
                        activations.append(activations[-1])
                policy.predict(obs, done=True)
                break

        if substep:
            expected = n_steps * frame_skip + 1
            while len(captured) < expected:
                captured.append(captured[-1])
            all_acts.append(np.array(captured[:expected]))   # (T, na)
        else:
            all_acts.append(np.array(activations))           # (T, na)

    return all_acts, capture_dt


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_stats(all_acts):
    """
    Parameters
    ----------
    all_acts : list of (T, n_muscles) arrays (possibly different T — padded to max)

    Returns
    -------
    mean : (T, n_muscles)
    sem  : (T, n_muscles)
    """
    max_len = max(a.shape[0] for a in all_acts)
    padded  = []
    for a in all_acts:
        if a.shape[0] < max_len:
            pad = np.tile(a[-1:], (max_len - a.shape[0], 1))
            a   = np.vstack([a, pad])
        padded.append(a)
    arr  = np.stack(padded)                              # (E, T, n_muscles)
    mean = arr.mean(axis=0)                              # (T, n_muscles)
    sem  = arr.std(axis=0, ddof=1) / np.sqrt(max(arr.shape[0], 1))
    return mean, sem


# ---------------------------------------------------------------------------
# Plotting — per-muscle individual figures
# ---------------------------------------------------------------------------

def plot_individual_muscles(dir_results, muscle_names, t_ms, save_dir, show):
    """
    One SVG per muscle.  Each figure shows mean ± 1 SEM activation over time,
    all 8 directions overlaid as coloured lines.

    dir_results : list of dicts (one per direction), each with keys:
        label, mean (T, n_muscles), sem (T, n_muscles)
    """
    n_muscles = len(muscle_names)
    muscle_dir = os.path.join(save_dir, "per_muscle")
    os.makedirs(muscle_dir, exist_ok=True)

    # Identify muscle group for each index (for subtitle)
    group_for = {}
    for grp, idxs in MUSCLE_GROUPS.items():
        for i in idxs:
            group_for[i] = grp

    for m_idx in range(n_muscles):
        name  = muscle_names[m_idx]
        group = group_for.get(m_idx, "")
        fig, ax = plt.subplots(figsize=(8, 4))

        for d_idx, res in enumerate(dir_results):
            color = DIRECTION_COLORS[d_idx]
            mn    = res["mean"][:, m_idx]
            se    = res["sem"][:, m_idx]
            ax.plot(t_ms, mn, color=color, linewidth=1.8, label=res["label"])
            ax.fill_between(t_ms, mn - se, mn + se, alpha=0.18, color=color)

        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Activation")
        ax.set_title(f"{name}  [{group}]", fontsize=12)
        ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper right")
        ax.xaxis.set_major_locator(mtick.MultipleLocator(100))
        ax.xaxis.set_minor_locator(mtick.MultipleLocator(20))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25)

        plt.tight_layout()
        path = os.path.join(muscle_dir, f"muscle_{m_idx:02d}_{name}.svg")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

    print(f"  Saved {n_muscles} individual muscle SVGs → {muscle_dir}/")


# ---------------------------------------------------------------------------
# Plotting — DoF-representative summary (one panel per selected muscle)
# ---------------------------------------------------------------------------

def plot_dof_summary(dir_results, muscle_names, t_ms, save_path, show):
    """
    One row of panels, one per muscle in muscle_names.
    Each panel overlays all 8 reach directions (mean ± 1 SEM).
    Muscle title includes its DoF label from DOF_MUSCLES when available.
    """
    dof_label = {m: lbl for m, lbl in DOF_MUSCLES}
    n = len(muscle_names)
    fig, axes = plt.subplots(1, n, figsize=(n * 3.5, 4),
                             sharey=True, sharex=True)
    if n == 1:
        axes = [axes]

    for ax, m_idx in zip(axes, range(n)):
        name = muscle_names[m_idx]
        for d_idx, res in enumerate(dir_results):
            mn = res["mean"][:, m_idx]
            se = res["sem"][:, m_idx]
            ax.plot(t_ms, mn, color=DIRECTION_COLORS[d_idx],
                    linewidth=1.8, label=res["label"])
            ax.fill_between(t_ms, mn - se, mn + se,
                            alpha=0.18, color=DIRECTION_COLORS[d_idx])
        subtitle = dof_label.get(name, "")
        ax.set_title(f"{name}\n{subtitle}", fontsize=9)
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Time (ms)", fontsize=8)
        ax.xaxis.set_major_locator(mtick.MultipleLocator(100))
        ax.xaxis.set_minor_locator(mtick.MultipleLocator(20))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)

    axes[0].set_ylabel("Activation", fontsize=9)

    handles = [
        plt.Line2D([0], [0], color=DIRECTION_COLORS[i], linewidth=2,
                   label=DIRECTION_LABELS[i])
        for i in range(len(dir_results))
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, fontsize=7,
               frameon=True, framealpha=0.9, bbox_to_anchor=(0.99, 1.08))

    plt.suptitle("DoF-representative muscle activation profiles  (mean ± 1 SEM)",
                 y=1.04, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved DoF summary: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plotting — grid overview (all muscles, all directions)
# ---------------------------------------------------------------------------

def plot_muscle_grid(dir_results, muscle_names, t_ms, save_path, show,
                     group_separators=True):
    """
    Grid of subplots (n_muscles panels).  Columns = muscles sorted by group.
    Each panel: all 8 directions overlaid.
    """
    n_muscles = len(muscle_names)
    n_cols = 8
    n_rows = int(np.ceil(n_muscles / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.6, n_rows * 2.2),
                             sharex=True, sharey=True)
    axes = axes.ravel()

    for m_idx in range(n_muscles):
        ax   = axes[m_idx]
        name = muscle_names[m_idx]
        for d_idx, res in enumerate(dir_results):
            mn = res["mean"][:, m_idx]
            se = res["sem"][:, m_idx]
            ax.plot(t_ms, mn, color=DIRECTION_COLORS[d_idx], linewidth=1.2)
            ax.fill_between(t_ms, mn - se, mn + se,
                            alpha=0.12, color=DIRECTION_COLORS[d_idx])
        ax.set_title(name, fontsize=7, pad=2)
        ax.set_ylim(0, 1.05)
        ax.xaxis.set_major_locator(mtick.MultipleLocator(200))
        ax.tick_params(labelsize=5)

    # Hide unused panels
    for ax in axes[n_muscles:]:
        ax.set_visible(False)

    # Group separator lines (draw a light box around each group)
    if group_separators:
        group_names = list(MUSCLE_GROUPS.keys())
        group_colors = {"Shoulder": "#4878d0", "Elbow": "#d65f5f", "Wrist": "#6acc65"}
        for grp, idxs in MUSCLE_GROUPS.items():
            row0, col0 = divmod(idxs[0],  n_cols)
            row1, col1 = divmod(idxs[-1], n_cols)
            for i in idxs:
                row, col = divmod(i, n_cols)
                for spine in axes[i].spines.values():
                    spine.set_edgecolor(group_colors.get(grp, "gray"))
                    spine.set_linewidth(1.5)

    # Shared axis labels
    fig.text(0.5, 0.01, "Time (ms)", ha="center", fontsize=10)
    fig.text(0.01, 0.5, "Activation", va="center", rotation="vertical", fontsize=10)

    # Legend for directions (top-right of figure)
    handles = [
        plt.Line2D([0], [0], color=DIRECTION_COLORS[i], linewidth=2,
                   label=DIRECTION_LABELS[i])
        for i in range(len(dir_results))
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2,
               fontsize=7, frameon=True, framealpha=0.9,
               bbox_to_anchor=(0.99, 0.99))

    # Group color legend
    group_handles = [
        plt.Line2D([0], [0], color=c, linewidth=3, label=g)
        for g, c in {"Shoulder (#4878d0)": "#4878d0",
                     "Elbow (#d65f5f)":    "#d65f5f",
                     "Wrist (#6acc65)":    "#6acc65"}.items()
    ]
    group_handles2 = [
        plt.Rectangle((0, 0), 1, 1,
                       facecolor="none", edgecolor=c, linewidth=1.5,
                       label=g)
        for g, c in {"Shoulder": "#4878d0",
                     "Elbow":    "#d65f5f",
                     "Wrist":    "#6acc65"}.items()
    ]
    fig.legend(handles=group_handles2, loc="upper left", ncol=1,
               fontsize=7, frameon=True, framealpha=0.9,
               bbox_to_anchor=(0.01, 0.99), title="Group", title_fontsize=7)

    plt.suptitle("Muscle activation profiles — all muscles × all directions\n"
                 "(mean ± 1 SEM)", y=1.002, fontsize=11)
    plt.tight_layout(rect=[0.02, 0.02, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved grid: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plotting — heatmap (muscles × time)
# ---------------------------------------------------------------------------

def plot_heatmap(mean_acts, t_ms, muscle_names, title, save_path, show):
    """
    Heatmap of mean activation: rows = muscles, cols = time.
    mean_acts : (T, n_muscles) — mean across episodes (and optionally directions)
    """
    data = mean_acts.T   # (n_muscles, T)
    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.imshow(data, aspect="auto", origin="upper",
                   cmap="hot", vmin=0, vmax=1,
                   extent=[t_ms[0], t_ms[-1], len(muscle_names) - 0.5, -0.5])

    # Y-axis: muscle names
    ax.set_yticks(range(len(muscle_names)))
    ax.set_yticklabels(muscle_names, fontsize=7)

    # Group separator lines
    for grp, idxs in MUSCLE_GROUPS.items():
        boundary = idxs[-1] + 0.5
        if boundary < len(muscle_names):
            ax.axhline(boundary, color="white", linewidth=1.2, alpha=0.6)

    # Group labels on the right
    group_colors_ax = {"Shoulder": "#4878d0", "Elbow": "#d65f5f", "Wrist": "#6acc65"}
    for grp, idxs in MUSCLE_GROUPS.items():
        mid = (idxs[0] + idxs[-1]) / 2.0
        ax.text(t_ms[-1] + (t_ms[-1] - t_ms[0]) * 0.01, mid, grp,
                va="center", ha="left", fontsize=8,
                color=group_colors_ax[grp], fontweight="bold")

    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.set_ylabel("Muscle", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(100))

    plt.colorbar(im, ax=ax, label="Mean activation", fraction=0.02, pad=0.12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved heatmap: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plotting — per-direction heatmaps (one row per direction, one column per time)
# ---------------------------------------------------------------------------

def plot_per_direction_heatmaps(dir_results, t_ms, muscle_names,
                                save_path, show):
    """
    8-row figure: each row = one reach direction heatmap (muscles × time).
    """
    n_dir = len(dir_results)
    fig, axes = plt.subplots(n_dir, 1,
                             figsize=(14, 2.5 * n_dir),
                             sharex=True)

    for ax, res in zip(axes, dir_results):
        data = res["mean"].T    # (n_muscles, T)
        im = ax.imshow(data, aspect="auto", origin="upper",
                       cmap="hot", vmin=0, vmax=1,
                       extent=[t_ms[0], t_ms[-1],
                                len(muscle_names) - 0.5, -0.5])
        ax.set_yticks(range(0, len(muscle_names), 4))
        ax.set_yticklabels(muscle_names[::4], fontsize=6)
        ax.set_ylabel(res["label"], fontsize=8, rotation=0, labelpad=55)
        for grp, idxs in MUSCLE_GROUPS.items():
            boundary = idxs[-1] + 0.5
            if boundary < len(muscle_names):
                ax.axhline(boundary, color="white", linewidth=0.9, alpha=0.5)

    plt.colorbar(im, ax=axes[-1], label="Activation",
                 orientation="horizontal", fraction=0.03, pad=0.25)
    axes[-1].set_xlabel("Time (ms)", fontsize=10)
    axes[0].set_title("Muscle activation heatmaps — per direction\n"
                      "(mean across episodes)", fontsize=11)
    axes[-1].xaxis.set_major_locator(mtick.MultipleLocator(100))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved per-direction heatmaps: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Noise sweep helpers
# ---------------------------------------------------------------------------

def set_obs_noise(env, sigma):
    env.unwrapped.obs_noise_std = sigma


def plot_noise_heatmaps(noise_means, noise_levels, t_ms, muscle_names,
                        model_label, save_path, show):
    """
    Grid of heatmaps: one per noise level, averaged over seeds and directions.
    noise_means: list of (T, n_muscles) arrays, one per noise level.
    """
    n_noise = len(noise_levels)
    n_cols  = min(4, n_noise)
    n_rows  = int(np.ceil(n_noise / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 5, n_rows * 4),
                             sharex=True, sharey=True)
    axes = np.array(axes).ravel()

    for i, (noise, mean_acts) in enumerate(zip(noise_levels, noise_means)):
        ax   = axes[i]
        data = mean_acts.T
        im   = ax.imshow(data, aspect="auto", origin="upper",
                         cmap="hot", vmin=0, vmax=1,
                         extent=[t_ms[0], t_ms[-1],
                                 len(muscle_names) - 0.5, -0.5])
        ax.set_title(f"σ = {noise:.2f}", fontsize=9)
        ax.set_yticks(range(0, len(muscle_names), 4))
        ax.set_yticklabels(muscle_names[::4], fontsize=6)
        for grp, idxs in MUSCLE_GROUPS.items():
            boundary = idxs[-1] + 0.5
            if boundary < len(muscle_names):
                ax.axhline(boundary, color="white", linewidth=0.8, alpha=0.5)

    for ax in axes[n_noise:]:
        ax.set_visible(False)

    plt.colorbar(im, ax=axes[:n_noise], label="Activation",
                 fraction=0.015, pad=0.04)
    fig.text(0.5, 0.01, "Time (ms)", ha="center", fontsize=10)
    fig.text(0.01, 0.5, "Muscle", va="center", rotation="vertical", fontsize=10)
    plt.suptitle(f"{model_label} — muscle activations across noise levels\n"
                 "(mean over seeds and directions)", y=1.01, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved noise heatmaps: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_noise_grid(dir_results_by_noise, noise_levels, t_ms,
                    muscle_names, model_label, save_dir, show):
    """
    Per-muscle figure showing activation at each noise level (one colored line
    per noise level), averaged over seeds and directions.
    dir_results_by_noise : list (one per noise level) of (T, n_muscles) mean arrays
    """
    n_muscles = len(muscle_names)
    n_cols    = 8
    n_rows    = int(np.ceil(n_muscles / n_cols))
    cmap      = plt.cm.get_cmap("coolwarm", len(noise_levels))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.6, n_rows * 2.2),
                             sharex=True, sharey=True)
    axes = axes.ravel()

    for m_idx in range(n_muscles):
        ax = axes[m_idx]
        for n_idx, (noise, mean_acts) in enumerate(
                zip(noise_levels, dir_results_by_noise)):
            ax.plot(t_ms, mean_acts[:, m_idx],
                    color=cmap(n_idx), linewidth=1.4,
                    label=f"σ={noise:.2f}" if m_idx == 0 else "_")
        ax.set_title(muscle_names[m_idx], fontsize=7, pad=2)
        ax.set_ylim(0, 1.05)
        ax.xaxis.set_major_locator(mtick.MultipleLocator(200))
        ax.tick_params(labelsize=5)

    for ax in axes[n_muscles:]:
        ax.set_visible(False)

    # Legend: noise levels
    sm = ScalarMappable(cmap=cmap, norm=Normalize(
        vmin=noise_levels[0], vmax=noise_levels[-1]))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[:n_muscles], label="Noise σ",
                 fraction=0.015, pad=0.04, shrink=0.6)

    fig.text(0.5, 0.01, "Time (ms)", ha="center", fontsize=10)
    fig.text(0.01, 0.5, "Activation", va="center",
             rotation="vertical", fontsize=10)
    plt.suptitle(f"{model_label} — per-muscle activation across noise levels\n"
                 "(mean over seeds and directions)", y=1.002, fontsize=11)
    plt.tight_layout(rect=[0.02, 0.02, 0.95, 1])

    save_path = os.path.join(save_dir,
                             f"muscle_grid_noise_{model_label}.svg")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved noise grid: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main — single model
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Per-muscle activation profiles for all 8 reach directions.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--model", default=None,
                        help="Path to a single SB3/RecurrentPPO checkpoint")
    parser.add_argument("--mlp-template", default=None,
                        help="Checkpoint path template for MLP with {seed}")
    parser.add_argument("--rnn-template", default=None,
                        help="Checkpoint path template for RNN with {seed}")
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1, 11)))
    parser.add_argument("--noise-levels", nargs="+", type=float,
                        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps",    type=int, default=16)
    parser.add_argument("--save-dir", default="figures_muscles")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--substep",    action="store_true",
                        help="Record activations at every MuJoCo integration step")
    parser.add_argument("--muscles", nargs="+", default=None,
                        help="Subset of muscle names for focused DoF plot "
                             "(default: DELT1 DELT2 INFSP BIClong FCR)")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    show = not args.no_display

    env = gym.make("CenterReachOut-v0")
    muscle_names = get_muscle_names(env)
    n_muscles    = len(muscle_names)
    print(f"Detected {n_muscles} muscles: {muscle_names}")

    # ── Noise-sweep mode ────────────────────────────────────────────────────
    if args.mlp_template and args.rnn_template:
        noise_sweep(env, args, show, muscle_names)
        env.close()
        return

    # ── Single-model mode ───────────────────────────────────────────────────
    if not args.model:
        raise ValueError("Provide --model for single-model mode, or "
                         "--mlp-template and --rnn-template for noise-sweep mode.")

    policy = load_model(args.model, env)

    print("Discovering 8 reach targets...")
    targets = order_targets(discover_unique_targets(env, want=8))

    dir_results = []
    for idx, target in enumerate(targets):
        label = DIRECTION_LABELS[idx % len(DIRECTION_LABELS)]
        print(f"\n[{idx+1}/8] {label}  target={np.round(target, 4)}")

        all_acts, capture_dt = collect_condition(
            env, policy, target,
            n_episodes=args.episodes,
            n_steps=args.steps,
            substep=args.substep,
        )
        if not all_acts:
            print(f"  No data for {label}, skipping.")
            continue

        mean, sem = compute_stats(all_acts)
        print(f"  episodes={len(all_acts)}  T={mean.shape[0]}  "
              f"peak mean act={mean.max():.3f}")
        dir_results.append(dict(label=label, target=target,
                                mean=mean, sem=sem))

    if not dir_results:
        print("No data collected.")
        env.close()
        return

    T      = dir_results[0]["mean"].shape[0]
    step_ms = capture_dt * 1000.0
    t_ms    = np.arange(T) * step_ms

    # ── Individual muscle plots ──────────────────────────────────────────────
    print("\nSaving individual muscle plots...")
    plot_individual_muscles(dir_results, muscle_names, t_ms,
                            args.save_dir, show)

    # ── Grid overview ────────────────────────────────────────────────────────
    print("Saving muscle grid...")
    plot_muscle_grid(dir_results, muscle_names, t_ms,
                     save_path=os.path.join(args.save_dir, "muscle_grid.svg"),
                     show=show)

    # ── Heatmap: average across all directions ───────────────────────────────
    print("Saving heatmaps...")
    mean_all = np.mean([r["mean"] for r in dir_results], axis=0)   # (T, n_muscles)
    plot_heatmap(mean_all, t_ms, muscle_names,
                 title="Muscle activations — all directions averaged",
                 save_path=os.path.join(args.save_dir, "muscle_heatmap_alldir.svg"),
                 show=show)

    # ── Per-direction heatmaps ───────────────────────────────────────────────
    plot_per_direction_heatmaps(dir_results, t_ms, muscle_names,
                                save_path=os.path.join(
                                    args.save_dir, "muscle_heatmap_per_dir.svg"),
                                show=show)

    # ── DoF-representative muscle summary ────────────────────────────────────
    selected = args.muscles if args.muscles else [m for m, _ in DOF_MUSCLES]
    valid = [m for m in selected if m in muscle_names]
    if valid:
        print("Saving DoF muscle summary...")
        dir_results_f, muscle_names_f = filter_to_muscles(
            dir_results, muscle_names, valid)
        plot_dof_summary(dir_results_f, muscle_names_f, t_ms,
                         save_path=os.path.join(args.save_dir, "dof_muscles_summary.svg"),
                         show=show)
    else:
        print(f"Warning: none of {selected} found in muscle list, skipping DoF summary.")

    env.close()
    print("\nDone.")


# ---------------------------------------------------------------------------
# Noise-sweep mode
# ---------------------------------------------------------------------------

def noise_sweep(env, args, show, muscle_names):
    """
    For each noise level × {MLP, RNN}:
      - collect activation profiles from all seeds
      - average across seeds and directions
      - save per-muscle grid (noise levels as colored lines)
      - save per-noise-level heatmaps
    """
    substep = getattr(args, "substep", False)

    print("Discovering 8 reach targets...")
    targets = order_targets(discover_unique_targets(env, want=8))
    n_dir   = len(targets)

    # Load all policies once
    print(f"\nLoading policies for seeds {args.seeds} ...")
    policies = {}
    for seed in args.seeds:
        mlp_path = args.mlp_template.format(seed=seed)
        rnn_path = args.rnn_template.format(seed=seed)
        missing  = [p for p in (mlp_path, rnn_path) if not os.path.exists(p)]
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

    # Detect t_ms from a quick sample run
    sample_all_acts, capture_dt = collect_condition(
        env, list(policies[valid_seeds[0]].values())[0],
        targets[0], n_episodes=1, n_steps=args.steps, substep=substep
    )
    T      = sample_all_acts[0].shape[0] if sample_all_acts else args.steps
    step_ms = capture_dt * 1000.0
    t_ms    = np.arange(T) * step_ms

    # sweep_means[model_key] = list of (T, n_muscles), one per noise level
    sweep_means = {"MLP": [], "RNN": []}

    for noise in args.noise_levels:
        set_obs_noise(env, noise)
        print(f"=== noise σ={noise:.2f} ===")

        # act_bank[model_key][dir_idx] = list of (T, n_muscles) across seeds × episodes
        act_bank = {
            "MLP": {i: [] for i in range(n_dir)},
            "RNN": {i: [] for i in range(n_dir)},
        }

        for seed in valid_seeds:
            for model_key in ("MLP", "RNN"):
                policy = policies[seed][model_key]
                for dir_idx, target in enumerate(targets):
                    all_acts, _ = collect_condition(
                        env, policy, target,
                        n_episodes=args.episodes,
                        n_steps=args.steps,
                        substep=substep,
                    )
                    act_bank[model_key][dir_idx].extend(all_acts)
            print(f"  seed {seed} done")

        for model_key in ("MLP", "RNN"):
            # Merge all episodes across all directions for this (model, noise)
            all_merged = []
            for dir_idx in range(n_dir):
                all_merged.extend(act_bank[model_key][dir_idx])

            if not all_merged:
                sweep_means[model_key].append(np.zeros((T, len(muscle_names))))
                continue

            mean_all, _ = compute_stats(all_merged)
            # Trim or pad to T
            if mean_all.shape[0] > T:
                mean_all = mean_all[:T]
            elif mean_all.shape[0] < T:
                pad = np.tile(mean_all[-1:], (T - mean_all.shape[0], 1))
                mean_all = np.vstack([mean_all, pad])

            sweep_means[model_key].append(mean_all)

        print()

    set_obs_noise(env, 0.0)

    # ── Save figures ─────────────────────────────────────────────────────────
    for model_key in ("MLP", "RNN"):
        # Per-noise heatmaps grid
        plot_noise_heatmaps(
            sweep_means[model_key],
            args.noise_levels,
            t_ms, muscle_names, model_key,
            save_path=os.path.join(
                args.save_dir, f"muscle_noise_heatmaps_{model_key}.svg"),
            show=show,
        )

        # Per-muscle grid with noise as color
        plot_noise_grid(
            sweep_means[model_key],
            args.noise_levels,
            t_ms, muscle_names, model_key,
            save_dir=args.save_dir,
            show=show,
        )

    print("\nNoise sweep done.")


if __name__ == "__main__":
    main()
