"""
progression_analysis.py
=======================
1. COLLECT — Run policies at each training checkpoint, save neural data as
             .mat files (same format as jPCA_data_collection.py).
2. ANALYZE — Load those .mat files, fit jPCA, and plot 8 component scores
             as a function of training steps (10k → 10M, every 50k).

Configuration
-------------
  Edit the CONFIGURATION block below, then:

      cd scripts && python progression_analysis.py           # collect + analyze
      cd scripts && python progression_analysis.py --analyze-only   # skip collection
      cd scripts && python progression_analysis.py --collect-only   # skip analysis

Checkpoint template placeholders
---------------------------------
  {seed} — seed number
  {ts}   — raw timestep integer  (e.g. 50000, 500000, 10000000)
"""

import argparse
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.io
import jPCA
from jPCA.util import preprocess as _jpca_preprocess

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
DATA_DIR  = "jPCAData"
SAVE_DIR  = "figures_progression"
SEEDS     = [1, 2, 3, 4, 5, 6, 7]

# Every 50k up to 10M
TIMESTEPS_K = list(range(0, 3_001, 30))

# Milestones for rotational-dynamics phase-plane plots
MILESTONE_TIMESTEPS_K = list(range(0, 1_0001, 30))
MILESTONE_COLS = 10  # max phase-plane columns per MLP/RNN row-pair

# Checkpoint path templates — {seed} and {ts} are filled in at runtime.
# {ts} is the raw integer (e.g. 50000).  Adjust to match your directory layout.
MLP_CKPT_TEMPLATE = (
    r"D:\Research_Computational_Neuroscience\checkpoints\final_checkpoints"
    r"\MLP-seed-{seed}-final-reward-final_{ts}_steps.zip"
)
RNN_CKPT_TEMPLATE = (
    r"D:\Research_Computational_Neuroscience\checkpoints\final_checkpoints"
    r"\RNN-seed-{seed}-final-reward-final_{ts}_steps.zip"

)

# Output .mat filename templates — {ts} and {seed} filled at runtime.
MLP_MAT_TEMPLATE = "Progression-MLP-{ts}-seed-{seed}.mat"
RNN_MAT_TEMPLATE = "Progression-RNN-{ts}-seed-{seed}.mat"

# Collection settings
NUM_SAMPLES       = 10   # episodes averaged per condition
STEPS             = 16   # action steps per episode
TARGET_CONDITIONS = 8    # reach directions

# jPCA settings
NUM_JPCS = 4
TSTART   = 0.0
TEND     = 0.30

COMPONENT_META = [
    ("aspect",            "Aspect ratio"),
    ("monotonicity",      "Monotonicity"),
    ("speed_consistency", "Speed consistency"),
    ("tangentiality",     "Tangentiality"),
    ("pca_var_ratio",     "jPCA variance ratio\n(jPC planes)"),
    ("r2_skew",           "R² skew-symmetric\n(M_skew)"),
    ("r2_full",           "R² unconstrained\n(M_full)"),
    ("rgr",               "Rotational goodness\nof fit (RGR)"),
    ("tangling",          "Tangling\n(max Q)"),
]

MODEL_STYLES = {
    "MLP": dict(color="#ff7f0e", label="MLP"),
    "RNN": dict(color="#1f77b4", label="RNN"),
}

# ---------------------------------------------------------------------------
# Model loading  (mirrors jPCA_data_collection.py)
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


def _load_model(path, env):
    """Auto-detect PPO vs RecurrentPPO and return a unified wrapper."""
    from stable_baselines3 import PPO
    try:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(path, env=env)
        print(f"    Loaded RecurrentPPO")
        return _RecurrentWrapper(model)
    except Exception:
        pass
    model = PPO.load(path, env=env)
    print(f"    Loaded PPO")
    return _SB3Wrapper(model)


def _get_neural(policy_wrapper):
    """Read hidden-layer activations from the custom ActorCriticPolicy."""
    try:
        model = policy_wrapper.model
        act0 = model.policy.activations[0][0].detach().cpu().numpy().ravel()
        act1 = model.policy.activations[1][0].detach().cpu().numpy().ravel()
        return np.concatenate([act0, act1])
    except Exception:
        return np.zeros(512)

# ---------------------------------------------------------------------------
# Data collection  (mirrors jPCA_data_collection.py)
# ---------------------------------------------------------------------------

def _condition_key(env):
    obj = env.obs_dict["obj_pos"]
    return (round(float(obj[0]), 4), round(float(obj[1]), 4))


def _collect_data(policy_wrapper, env):
    """
    Collect NUM_SAMPLES episodes per condition across TARGET_CONDITIONS directions.
    Returns {cond_key: list-of-(STEPS, D)-arrays} for neural data.
    """
    total = []

    for _ in range(NUM_SAMPLES):
        sample = {}
        conditions_seen = set()

        for _ in range(TARGET_CONDITIONS * 5):
            if len(conditions_seen) >= TARGET_CONDITIONS:
                break
            env.reset()
            ckey = _condition_key(env)
            if ckey in conditions_seen:
                continue
            conditions_seen.add(ckey)

            policy_wrapper.reset()
            lstm_states = None
            episode_start = np.array([True])
            ep_neural = []

            for _ in range(STEPS):
                obs = env.get_obs()
                action, lstm_states = policy_wrapper.predict(
                    obs, lstm_states=lstm_states, episode_start=episode_start
                )
                ep_neural.append(_get_neural(policy_wrapper))
                obs, _, done, _ = env.step(action)
                episode_start = np.array([done], dtype=bool)

            sample[ckey] = np.array(ep_neural)

        total.append(sample)

    return total


def _average_data(total_list):
    """Average across samples → {int_idx: (STEPS, D)} sorted by condition key."""
    averaged = {}
    for sample in total_list:
        for ckey, arr in sample.items():
            averaged.setdefault(ckey, []).append(arr)
    for ckey in averaged:
        averaged[ckey] = np.mean(averaged[ckey], axis=0)
    sorted_keys = sorted(averaged)
    return {i: averaged[k] for i, k in enumerate(sorted_keys)}


def _save_mat(data_dict, path):
    """
    Save condition data to a .mat file in the Churchland struct format
    expected by load_mat_as_list() and jPCA_data_collection.py.
    data_dict : {int_idx: (T, D)}
    """
    n_conds = len(data_dict)
    times = np.arange(0, STEPS * 0.02, 0.02).reshape(-1, 1)
    dtype = [("A", "O"), ("times", "O")]
    struct = np.empty((n_conds,), dtype=dtype)
    for n in range(n_conds):
        struct["A"][n]     = data_dict.get(n, np.zeros((STEPS, 1)))
        struct["times"][n] = times
    scipy.io.savemat(path, {"Data": struct})

# ---------------------------------------------------------------------------
# Collection pipeline
# ---------------------------------------------------------------------------

def run_collection(model_key, ckpt_template, mat_template):
    """
    For every (seed, timestep) pair, check whether the .mat file already exists.
    If not, load the checkpoint, collect data, and save.
    """
    import gym
    import myosuite  # noqa: F401

    os.makedirs(DATA_DIR, exist_ok=True)
    env = gym.make("CenterReachOut-v0")

    try:
        for ts_k in TIMESTEPS_K:
            ts_raw = ts_k * 1000
            for seed in SEEDS:
                out_path = os.path.join(
                    DATA_DIR, mat_template.format(ts=ts_raw, seed=seed)
                )
                if os.path.exists(out_path):
                    print(f"  [{model_key}] {ts_k}k seed {seed}: exists, skipping")
                    continue

                ckpt = ckpt_template.format(seed=seed, ts=ts_raw)
                if not os.path.exists(ckpt):
                    print(f"  [{model_key}] {ts_k}k seed {seed}: checkpoint not found")
                    continue

                print(f"\n  [{model_key}] {ts_k}k seed {seed} — collecting...")
                try:
                    policy = _load_model(ckpt, env)
                    total  = _collect_data(policy, env)
                    data   = _average_data(total)
                    _save_mat(data, out_path)
                    print(f"    Saved {out_path}")
                except Exception as exc:
                    import traceback
                    print(f"    Error: {exc}")
                    traceback.print_exc()
    finally:
        env.close()

# ---------------------------------------------------------------------------
# File finding
# ---------------------------------------------------------------------------

def _find_mat(mat_template, seed, ts_k):
    ts_raw = ts_k * 1000
    # Raw integer format
    p = os.path.join(DATA_DIR, mat_template.format(ts=ts_raw, seed=seed))
    if os.path.exists(p):
        return p
    # Human-readable suffix fallback
    suffix = f"{ts_k // 1000}m" if (ts_k >= 1000 and ts_k % 1000 == 0) else f"{ts_k}k"
    p2 = os.path.join(DATA_DIR, mat_template.format(ts=suffix, seed=seed))
    if os.path.exists(p2):
        return p2
    return None

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_mat_as_list(path):
    """
    Load a progression .mat file → (datas, times).
    datas : list of (T, D) arrays, one per condition.
    times : list of floats in seconds.
    Returns (None, None) on failure.
    """
    try:
        mat = scipy.io.loadmat(path)
    except Exception:
        return None, None

    if "Data" not in mat:
        return None, None
    struct = mat["Data"]
    if not isinstance(struct, np.ndarray) or not struct.dtype.names:
        return None, None
    if "A" not in struct.dtype.names or "times" not in struct.dtype.names:
        return None, None

    datas, times_ref = [], None
    for a_cell, t_cell in zip(struct["A"].flatten(), struct["times"].flatten()):
        arr = np.array(a_cell)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.size == 0:
            continue
        datas.append(arr)
        if times_ref is None:
            times_ref = np.array(t_cell).ravel().tolist()

    return (datas, times_ref) if datas and times_ref else (None, None)

# ---------------------------------------------------------------------------
# Seed-averaged data loading
# ---------------------------------------------------------------------------

def _load_and_average_across_seeds(mat_template, ts_k):
    """
    Load .mat files for all SEEDS at ts_k, average condition arrays across seeds.
    Returns (datas, times) where datas is a list of (T, D) arrays, or (None, None).
    """
    all_datas = []
    times_ref = None
    for seed in SEEDS:
        path = _find_mat(mat_template, seed, ts_k)
        if path is None:
            continue
        datas, times = load_mat_as_list(path)
        if datas is None:
            continue
        all_datas.append(datas)
        if times_ref is None:
            times_ref = times

    if not all_datas:
        return None, None

    n_conds = min(len(d) for d in all_datas)
    averaged = []
    for c in range(n_conds):
        arrays = [d[c] for d in all_datas if c < len(d)]
        min_T = min(a.shape[0] for a in arrays)
        averaged.append(np.mean([a[:min_T] for a in arrays], axis=0))

    return averaged, times_ref


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _plane_metrics(P, dt=1.0, eps=1e-12):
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
    return dict(aspect=aspect, monotonicity=mono,
                speed_consistency=speed_consistency, tangentiality=tang,
                mean_omega=mean_omega)


def _composite_rotation_score(projected, jpca_var_capt, full_data_var, times,
                               num_planes=2):
    times_arr = np.asarray(times, float)
    dt = float(np.mean(np.diff(times_arr))) if times_arr.size >= 2 else 1.0
    jv = np.asarray(jpca_var_capt, float)
    var_pairs = np.array(
        [jv[i] + jv[i + 1] for i in range(0, len(jv) - 1, 2)], float
    )[:num_planes]
    combined_var_ratio = (float(np.sum(var_pairs) / full_data_var)
                          if full_data_var > 1e-12 else 0.0)

    plane_details = []
    pooled = dict(monotonicity=[], speed_consistency=[], tangentiality=[], mean_omega=[])
    aspect_vals = []

    for i in range(num_planes):
        x_idx, y_idx = 2 * i, 2 * i + 1
        buckets = dict(aspect=[], monotonicity=[], speed_consistency=[],
                       tangentiality=[], mean_omega=[])
        vr_p = (float(var_pairs[i] / full_data_var)
                if i < len(var_pairs) and full_data_var > 1e-12 else 0.0)

        for traj in projected:
            if traj.shape[1] <= y_idx:
                continue
            m = _plane_metrics(traj[:, [x_idx, y_idx]], dt=dt)
            if m is None:
                continue
            for k in buckets:
                buckets[k].append(m[k])

        if not buckets["aspect"]:
            plane_details.append({"score": np.nan, "var_ratio": vr_p,
                                   **{k: np.nan for k in buckets}})
            continue

        pm = {k: float(np.mean(v)) for k, v in buckets.items()}
        pQ = (pm["aspect"] * pm["monotonicity"] * pm["speed_consistency"]
              * pm["tangentiality"] * pm["mean_omega"] * vr_p)
        plane_details.append({"score": float(pQ), "var_ratio": vr_p, **pm})
        aspect_vals.append(pm["aspect"])
        for k in pooled:
            pooled[k].extend(buckets[k])

    if not aspect_vals or not pooled["monotonicity"]:
        nan_dict = {"score": np.nan, "var_ratio": combined_var_ratio,
                    "aspect": np.nan, **{k: np.nan for k in pooled}}
        return np.nan, nan_dict, plane_details

    pooled_means = {k: float(np.mean(v)) for k, v in pooled.items()}
    combined_aspect = float(np.mean(aspect_vals))
    Q = (combined_aspect * pooled_means["monotonicity"]
         * pooled_means["speed_consistency"] * pooled_means["tangentiality"]
         * pooled_means["mean_omega"] * combined_var_ratio)
    combined = {"score": float(Q), "aspect": combined_aspect,
                "var_ratio": combined_var_ratio, **pooled_means}
    return float(Q), combined, plane_details


def _compute_rgr(datasB, times, jpca_model, tstart=None, tend=None, eps=1e-12):
    times_list = list(times) if not isinstance(times, list) else times
    ts = tstart if tstart is not None else times_list[0]
    te = tend   if tend   is not None else times_list[-1]
    try:
        processed, _, _ = _jpca_preprocess(
            datasB, times_list, tstart=ts, tend=te,
            pca=True, num_pcs=6, subtract_cc_mean=True,
        )
    except Exception:
        return np.nan, np.nan, np.nan

    X     = np.concatenate([x[:-1] for x in processed])
    X_dot = np.concatenate([np.diff(x, axis=0) for x in processed])
    M_lstq, _, _, _ = np.linalg.lstsq(X, X_dot, rcond=None)
    M_full = M_lstq.T

    SS_tot = float(np.sum((X_dot - X_dot.mean(axis=0)) ** 2))
    if SS_tot < eps:
        return np.nan, np.nan, np.nan

    r2_skew = 1.0 - float(np.sum((X_dot - X @ jpca_model.M_skew.T) ** 2)) / SS_tot
    r2_full = 1.0 - float(np.sum((X_dot - X @ M_full.T) ** 2)) / SS_tot
    rgr = float(r2_skew / r2_full) if abs(r2_full) > eps else np.nan
    return float(rgr), float(r2_skew), float(r2_full)

def _compute_tangling(datas, times, num_pcs=6, alpha=0.1):
    """
    Python port of tangleAnalysis.m (Russo et al. 2018).
    Returns max(Q) — peak tangling index across all time points.

    Algorithm:
      1. Stack all conditions → mean-centre → PCA to num_pcs.
      2. Estimate per-condition derivatives; correct for dt.
      3. For every pair (t1, t2):
             q = ||Xdot_t1 - Xdot_t2||² / (||X_t1 - X_t2||² + c)
         where c = 0.1 * sum(var(X))  [Russo et al. scale-invariance constant].
      4. Q[t] = max_j q(t, j).  Return max(Q).
    """
    times_arr = np.asarray(times, float)
    dt = float(np.mean(np.diff(times_arr))) if times_arr.size >= 2 else 0.02

    A = np.concatenate(datas, axis=0).astype(float)
    ends   = np.cumsum([d.shape[0] for d in datas])
    starts = np.concatenate([[0], ends[:-1]])

    A -= A.mean(axis=0, keepdims=True)

    n_pcs = min(num_pcs, A.shape[1], A.shape[0] - 1)
    if n_pcs < 1:
        return np.nan
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    X = A @ Vt[:n_pcs].T  # (T_total, n_pcs)

    X_dot = np.zeros_like(X)
    for s, e in zip(starts, ends):
        d = np.diff(X[s:e], axis=0)
        X_dot[s:e] = np.vstack([d[[0]], d])  # pad first row so same length
    X_dot /= dt

    constant = alpha * float(np.sum(np.var(X, axis=0)))

    diff_state = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    diff_deriv = np.sum((X_dot[:, None, :] - X_dot[None, :, :]) ** 2, axis=-1)
    q_mat = diff_deriv / (diff_state + constant)
    np.fill_diagonal(q_mat, 0.0)

    return float(q_mat.max(axis=1).max())


# ---------------------------------------------------------------------------
# Per-file scoring
# ---------------------------------------------------------------------------

def compute_components(path):
    """Return 9-component dict for one .mat file, or None on failure."""
    datas, times = load_mat_as_list(path)
    if datas is None:
        return None

    n_conds = len(datas)
    D = datas[0].shape[1]
    num_jpcs = min(NUM_JPCS, D, n_conds - 1)
    if num_jpcs < 2:
        return None

    # Use actual time range from the file — avoids TSTART/TEND not-in-list
    # errors when files were saved with a different number of steps.
    tstart = times[0]
    tend   = times[-1]

    try:
        jpca_model = jPCA.JPCA(num_jpcs=num_jpcs)
        projected, full_data_var, pca_var_capt, jpca_var_capt = jpca_model.fit(
            datas, times=times, tstart=tstart, tend=tend
        )
    except Exception as e:
        print(f"    jPCA failed: {e}")
        return None

    _, combined, _ = _composite_rotation_score(
        projected, jpca_var_capt, full_data_var, times
    )
    rgr, r2_skew, r2_full = _compute_rgr(datas, times, jpca_model, tstart=tstart, tend=tend)
    tangling = _compute_tangling(datas, times)

    return {
        "aspect":            combined.get("aspect", np.nan),
        "monotonicity":      combined.get("monotonicity", np.nan),
        "speed_consistency": combined.get("speed_consistency", np.nan),
        "tangentiality":     combined.get("tangentiality", np.nan),
        "pca_var_ratio":     combined.get("var_ratio", np.nan),
        "r2_skew":           r2_skew,
        "r2_full":           r2_full,
        "rgr":               rgr,
        "tangling":          tangling,
    }

# ---------------------------------------------------------------------------
# Analysis collection loop
# ---------------------------------------------------------------------------

def collect_scores_for_seed(mat_template, timesteps_k, seed):
    """
    Returns {ts_k: {component: float|nan}} for a single seed.
    """
    comp_keys = [k for k, _ in COMPONENT_META]
    result = {ts: {c: np.nan for c in comp_keys} for ts in timesteps_k}

    for ts_k in timesteps_k:
        path = _find_mat(mat_template, seed, ts_k)
        if path is None:
            continue
        comps = compute_components(path)
        if comps is None:
            continue
        for c in comp_keys:
            v = comps.get(c, np.nan)
            result[ts_k][c] = float(v) if np.isfinite(v) else np.nan

        found = sum(1 for c in comp_keys if np.isfinite(result[ts_k][c]))
        print(f"  seed {seed}  {ts_k:>6}k : {found}/{len(comp_keys)} components")

    return result


def collect_scores(mat_template, timesteps_k):
    """
    Returns {ts_k: {component: [seed_values]}} for all timesteps and seeds.
    Kept for backwards compatibility; per-seed analysis uses collect_scores_for_seed.
    """
    comp_keys = [k for k, _ in COMPONENT_META]
    result = {ts: {c: [] for c in comp_keys} for ts in timesteps_k}

    for ts_k in timesteps_k:
        for seed in SEEDS:
            path = _find_mat(mat_template, seed, ts_k)
            if path is None:
                continue
            comps = compute_components(path)
            if comps is None:
                continue
            for c in comp_keys:
                v = comps.get(c, np.nan)
                if np.isfinite(v):
                    result[ts_k][c].append(v)

        n_seeds = max((len(result[ts_k][c]) for c in comp_keys), default=0)
        print(f"  {ts_k:>6}k : {n_seeds} seeds")

    return result

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _format_x(ts_k):
    ts = ts_k * 1000
    if ts >= 1_000_000 and ts % 1_000_000 == 0:
        return f"{ts // 1_000_000}M"
    if ts >= 1_000_000:
        return f"{ts / 1_000_000:.1f}M"
    return f"{ts_k}k"


def plot_progression(mlp_data, rnn_data, save_path=None, show=False):
    ts_list = sorted(mlp_data.keys())
    ticks = [ts_list[0]] + [t for t in ts_list if t >= 1000 and t % 1000 == 0]

    ncols = 3
    nrows = int(np.ceil(len(COMPONENT_META) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
    axes_flat = axes.flatten()

    for ax_idx, (comp_key, comp_label) in enumerate(COMPONENT_META):
        ax = axes_flat[ax_idx]

        for model_key, data in [("MLP", mlp_data), ("RNN", rnn_data)]:
            style = MODEL_STYLES[model_key]
            xs, means, stds = [], [], []

            for ts in ts_list:
                vals = data[ts].get(comp_key, [])
                if not vals:
                    continue
                arr = np.asarray(vals, float)
                xs.append(ts)
                means.append(float(np.mean(arr)))
                stds.append(
                    float(np.std(arr, ddof=1))
                    if len(arr) > 1 else 0.0
                )

            if not xs:
                continue

            xs    = np.array(xs)
            means = np.array(means)
            stds  = np.array(stds)

            ax.plot(xs, means, color=style["color"], linewidth=1.8,
                    label=style["label"])
            ax.fill_between(xs, means - stds, means + stds,
                            color=style["color"], alpha=0.18)

        ax.set_title(comp_label, fontsize=10)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_xticks(ticks)
        ax.set_xticklabels([_format_x(t) for t in ticks], rotation=45, fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25, linestyle="--")

        if ax_idx >= ncols:
            ax.set_xlabel("Training steps", fontsize=9)

    axes_flat[0].legend(frameon=False, fontsize=9)

    plt.suptitle(
        "jPCA Component Scores vs Training Steps — MLP vs RNN (mean ± STD across seeds)",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_progression_for_seed(mlp_data, rnn_data, seed, save_path=None, show=False):
    """
    Single-seed variant: no SEM shading, one line per model.
    mlp_data / rnn_data : {ts_k: {component: float|nan}}
    """
    ts_list = sorted(mlp_data.keys())
    ticks = [ts_list[0]] + [t for t in ts_list if t >= 1000 and t % 1000 == 0]

    ncols = 3
    nrows = int(np.ceil(len(COMPONENT_META) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
    axes_flat = axes.flatten()

    for ax_idx, (comp_key, comp_label) in enumerate(COMPONENT_META):
        ax = axes_flat[ax_idx]

        for model_key, data in [("MLP", mlp_data), ("RNN", rnn_data)]:
            style = MODEL_STYLES[model_key]
            xs, ys = [], []

            for ts in ts_list:
                v = data[ts].get(comp_key, np.nan)
                if np.isfinite(v):
                    xs.append(ts)
                    ys.append(v)

            if xs:
                ax.plot(xs, ys, color=style["color"], linewidth=1.8,
                        label=style["label"])

        ax.set_title(comp_label, fontsize=10)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_xticks(ticks)
        ax.set_xticklabels([_format_x(t) for t in ticks], rotation=45, fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25, linestyle="--")

        if ax_idx >= ncols:
            ax.set_xlabel("Training steps", fontsize=9)

    axes_flat[0].legend(frameon=False, fontsize=9)

    plt.suptitle(
        f"jPCA Component Scores vs Training Steps — MLP vs RNN  (seed {seed})",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)

# ---------------------------------------------------------------------------
# Rotational-dynamics phase-plane plots at 1M milestones
# ---------------------------------------------------------------------------

_COND_COLORS = plt.cm.hsv(np.linspace(0, 1, TARGET_CONDITIONS, endpoint=False))


def _draw_phase_plane(ax, projected, model_key):
    """Plot jPC1 vs jPC2 trajectories for all conditions on ax."""
    n_conds = len(projected)
    colors = plt.cm.hsv(np.linspace(0, 1, n_conds, endpoint=False))
    for cond_idx, traj in enumerate(projected):
        x, y = traj[:, 0], traj[:, 1]
        c = colors[cond_idx]
        ax.plot(x, y, color=c, linewidth=1.2, alpha=0.9)
        mid = max(1, len(x) // 2)
        ax.annotate(
            "", xy=(x[mid], y[mid]), xytext=(x[mid - 1], y[mid - 1]),
            arrowprops=dict(arrowstyle="->", color=c, lw=0.9),
        )
    ax.axhline(0, color="k", linewidth=0.3, alpha=0.4)
    ax.axvline(0, color="k", linewidth=0.3, alpha=0.4)
    ax.set_aspect("equal", "datalim")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=5)


def plot_rotational_dynamics_milestones(save_path=None, show=False):
    """
    Wrapping grid: each block of MILESTONE_COLS milestones occupies 2 rows
    (MLP on top, RNN on bottom).  Handles any number of milestones cleanly.
    """
    milestones  = MILESTONE_TIMESTEPS_K
    n_miles     = len(milestones)
    n_blocks    = int(np.ceil(n_miles / MILESTONE_COLS))
    ncols       = min(n_miles, MILESTONE_COLS)
    nrows       = 2 * n_blocks  # MLP row + RNN row per block

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 2.2, nrows * 2.5),
                             squeeze=False)

    model_items = [("MLP", MLP_MAT_TEMPLATE), ("RNN", RNN_MAT_TEMPLATE)]

    for mile_idx, ts_k in enumerate(milestones):
        block = mile_idx // MILESTONE_COLS
        col   = mile_idx %  MILESTONE_COLS

        for model_row, (model_key, mat_template) in enumerate(model_items):
            row = 2 * block + model_row
            ax  = axes[row, col]

            datas, times = _load_and_average_across_seeds(mat_template, ts_k)
            if datas is None:
                ax.set_visible(False)
                continue

            n_conds  = len(datas)
            D        = datas[0].shape[1]
            num_jpcs = min(NUM_JPCS, D, n_conds - 1)
            if num_jpcs < 2:
                ax.set_visible(False)
                continue

            tstart, tend = times[0], times[-1]
            try:
                jpca_model = jPCA.JPCA(num_jpcs=num_jpcs)
                projected, _, _, _ = jpca_model.fit(
                    datas, times=times, tstart=tstart, tend=tend
                )
            except Exception as e:
                print(f"  [{model_key}] {ts_k}k jPCA failed: {e}")
                ax.set_visible(False)
                continue

            _draw_phase_plane(ax, projected, model_key)

            if col == 0:
                ax.set_ylabel(f"{model_key}\njPC2", fontsize=8)
            if model_row == 1:
                ax.set_xlabel("jPC1", fontsize=7)
            if model_row == 0:
                ax.set_title(_format_x(ts_k), fontsize=9)

    # Hide any trailing empty cells in the last block
    for spare in range(n_miles, n_blocks * MILESTONE_COLS):
        col = spare % MILESTONE_COLS
        for model_row in range(2):
            axes[2 * (n_blocks - 1) + model_row, col].set_visible(False)

    plt.suptitle(
        "Rotational Dynamics — jPC1 vs jPC2 (mean across seeds)",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Collect progression .mat files and plot jPCA component scores."
    )
    parser.add_argument("--analyze-only", action="store_true",
                        help="Skip data collection, only run analysis on existing .mat files.")
    parser.add_argument("--collect-only", action="store_true",
                        help="Only collect and save .mat files, skip analysis.")
    parser.add_argument("--milestones-only", action="store_true",
                        help="Skip collection and component analysis; only plot "
                             "rotational dynamics at 1M milestones.")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ── Collection ────────────────────────────────────────────────────────────
    if not args.analyze_only:
        print("\n=== Collecting MLP data ===")
        run_collection("MLP", MLP_CKPT_TEMPLATE, MLP_MAT_TEMPLATE)

        print("\n=== Collecting RNN data ===")
        run_collection("RNN", RNN_CKPT_TEMPLATE, RNN_MAT_TEMPLATE)

    if args.collect_only:
        print("\nCollection complete.")
        return

    # ── Rotational-dynamics phase planes at 1M milestones ────────────────────
    if not args.milestones_only:
        pass  # placeholder; milestones always run below

    print("\n=== Plotting rotational dynamics at 1M milestones ===")
    milestone_path = os.path.join(SAVE_DIR, "rotational_dynamics_milestones.svg")
    plot_rotational_dynamics_milestones(save_path=milestone_path)

    if args.milestones_only:
        print("\nDone.")
        return

    # ── Per-seed component analysis ───────────────────────────────────────────
    for seed in SEEDS:
        print(f"\n=== Analyzing seed {seed} — MLP ===")
        mlp_seed = collect_scores_for_seed(MLP_MAT_TEMPLATE, TIMESTEPS_K, seed)

        print(f"\n=== Analyzing seed {seed} — RNN ===")
        rnn_seed = collect_scores_for_seed(RNN_MAT_TEMPLATE, TIMESTEPS_K, seed)

        save_path = os.path.join(SAVE_DIR, f"progression_components_seed_{seed}.svg")
        plot_progression_for_seed(mlp_seed, rnn_seed, seed, save_path=save_path)

    # ── Averaged across seeds (mean ± STD) ───────────────────────────────────
    print("\n=== Collecting averaged scores — MLP ===")
    mlp_all = collect_scores(MLP_MAT_TEMPLATE, TIMESTEPS_K)

    print("\n=== Collecting averaged scores — RNN ===")
    rnn_all = collect_scores(RNN_MAT_TEMPLATE, TIMESTEPS_K)

    avg_path = os.path.join(SAVE_DIR, "progression_components_all_seeds.svg")
    plot_progression(mlp_all, rnn_all, save_path=avg_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
