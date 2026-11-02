"""
Direct Current Analysis for RecurrentPPO (LSTM) models.

Quantifies, per LSTM neuron, how much drive comes from three sources:
  1. Sensory feedback  : W_ih · x_t            (input-to-hidden weights × observation)
  2. Recurrent (h)     : W_hh · h_{t-1}        (hidden-to-hidden weights × prev h-state)
  3. Cell memory (c)   : f_t ⊙ c_{t-1}         (forget gate × prev cell state)

Sources 1 and 2 are linear projections (same as before).
Source 3 is the nonlinear memory retention term: how much of the previous cell state
c_{t-1} survives into c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t.
Also tracked: new_write = i_t ⊙ g_t (the incoming information written into c_t).

PyTorch LSTM gate order in weight matrices: [input(i), forget(f), cell(g), output(o)]

Single model:
    python direct_current_analysis.py --model scripts/RNN-seed-1-final.zip

Multiple seeds (averaged):
    python direct_current_analysis.py --model-pattern "scripts/RNN-seed-{seed}-final.zip" --seeds 1 2 3 4 5

Compare noise levels:
    python direct_current_analysis.py --model-pattern "scripts/RNN-seed-{seed}-final.zip" --seeds 1 2 3 --noise-levels 0 0.05 0.1 0.15 0.2 0.25 0.3

Omit --noise-levels to use the default sweep (same span as scripts/robustness.py, plus 0).
For a single quick run: --noise-levels 0
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

import gym
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import register_environment  # registers CenterReachOut-v0
except gym.error.Error:
    pass  # already registered (e.g. by myosuite on import)

# Matches scripts/robustness.py NOISE_LEVELS, with 0 for no-noise baseline.
DEFAULT_NOISE_LEVELS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_rnn_model(model_path):
    from sb3_contrib import RecurrentPPO
    model = RecurrentPPO.load(model_path, device="cpu")
    return model


def get_lstm_weights(model):
    sd = model.policy.state_dict()
    W_sensory   = sd["lstm_actor.weight_ih_l0"].cpu().numpy()
    W_recurrent = sd["lstm_actor.weight_hh_l0"].cpu().numpy()
    b_ih        = sd["lstm_actor.bias_ih_l0"].cpu().numpy()
    b_hh        = sd["lstm_actor.bias_hh_l0"].cpu().numpy()
    hidden_dim  = W_recurrent.shape[1]
    print(f"  W_sensory   {W_sensory.shape}  (4×{hidden_dim} gates × {W_sensory.shape[1]} obs dims)")
    print(f"  W_recurrent {W_recurrent.shape}  (4×{hidden_dim} gates × {hidden_dim} hidden units)")
    return W_sensory, W_recurrent, b_ih, b_hh, hidden_dim


# ---------------------------------------------------------------------------
# Rollout collection  (now also tracks c_prev)
# ---------------------------------------------------------------------------

def run_rollouts(model, env, n_episodes, steps_per_episode=16):
    """Collect observations, h_{t-1}, and c_{t-1} across rollouts.

    Returns
    -------
    observations : (T, obs_dim)
    prev_hiddens : (T, hidden_dim)   h_{t-1}
    prev_cells   : (T, hidden_dim)   c_{t-1}
    """
    all_obs    = []
    all_h_prev = []
    all_c_prev = []

    for ep in range(n_episodes):
        obs           = env.reset()
        lstm_states   = None
        episode_start = np.array([True])

        for _ in range(steps_per_episode):
            if lstm_states is not None:
                h_prev = lstm_states[0][0, 0, :].copy()
                c_prev = lstm_states[1][0, 0, :].copy()
            else:
                h_prev = np.zeros(model.policy.lstm_actor.hidden_size)
                c_prev = np.zeros(model.policy.lstm_actor.hidden_size)

            all_obs.append(obs.flatten())
            all_h_prev.append(h_prev)
            all_c_prev.append(c_prev)

            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_start,
                deterministic=True,
            )
            obs, _, done, _ = env.step(action)
            episode_start = np.array([done])
            if done:
                break

        if (ep + 1) % 20 == 0:
            print(f"    Episode {ep+1}/{n_episodes}")

    return (np.stack(all_obs, axis=0),
            np.stack(all_h_prev, axis=0),
            np.stack(all_c_prev, axis=0))


# ---------------------------------------------------------------------------
# Current computation
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def compute_gate_currents(W_sensory, W_recurrent, observations, prev_hiddens):
    """Linear sensory and recurrent drive (pre-activation, gate-averaged).

    Returns
    -------
    C_sensory   : (T, hidden_dim)  mean |W_ih · x_t| across 4 gates
    C_recurrent : (T, hidden_dim)  mean |W_hh · h_{t-1}| across 4 gates
    """
    hidden_dim      = W_recurrent.shape[1]
    C_sensory_raw   = observations  @ W_sensory.T
    C_recurrent_raw = prev_hiddens  @ W_recurrent.T
    C_sensory   = np.abs(C_sensory_raw  .reshape(-1, 4, hidden_dim)).mean(axis=1)
    C_recurrent = np.abs(C_recurrent_raw.reshape(-1, 4, hidden_dim)).mean(axis=1)
    return C_sensory, C_recurrent


def compute_memory_current(W_sensory, W_recurrent, b_ih, b_hh,
                           observations, prev_hiddens, prev_cells):
    """Cell-state memory retention and new-write currents.

    Computes full gate activations (with nonlinearities) to evaluate:
      retention  = |f_t ⊙ c_{t-1}|   — past cell state preserved into c_t
      new_write  = |i_t ⊙ g_t|        — new information written into c_t

    where f_t and i_t are the forget and input gates, g_t is the cell gate,
    and c_{t-1} is the previous cell state.

    PyTorch gate order in weight rows: [i, f, g, o] × hidden_dim

    Returns
    -------
    retention : (T, hidden_dim)   |f_t ⊙ c_{t-1}| per timestep per neuron
    new_write : (T, hidden_dim)   |i_t ⊙ g_t|     per timestep per neuron
    """
    hidden_dim = W_recurrent.shape[1]

    # Full gate pre-activations: (T, 4*hidden_dim)
    pre = (observations @ W_sensory.T + b_ih
           + prev_hiddens  @ W_recurrent.T + b_hh)
    pre = pre.reshape(-1, 4, hidden_dim)   # (T, 4, hidden_dim)

    # Gate activations — PyTorch order: i=0, f=1, g=2, o=3
    i_gate = _sigmoid(pre[:, 0, :])        # input gate
    f_gate = _sigmoid(pre[:, 1, :])        # forget gate
    g_gate = np.tanh(pre[:, 2, :])         # cell gate

    # Memory retention: how much of c_{t-1} survives
    retention = np.abs(f_gate * prev_cells)     # (T, hidden_dim)

    # New write: how much new information enters c_t
    new_write = np.abs(i_gate * g_gate)          # (T, hidden_dim)

    return retention, new_write


def compute_ratios(C_sensory, C_recurrent, C_memory):
    """Compute per-neuron mean currents and pairwise ratios.

    Returns
    -------
    mean_sensory   : (hidden_dim,)
    mean_recurrent : (hidden_dim,)
    mean_memory    : (hidden_dim,)
    ratio_rec_sens : (hidden_dim,)  recurrent / sensory
    ratio_mem_sens : (hidden_dim,)  memory    / sensory
    """
    mean_sensory   = C_sensory.mean(axis=0)
    mean_recurrent = C_recurrent.mean(axis=0)
    mean_memory    = C_memory.mean(axis=0)
    ratio_rec_sens = mean_recurrent / (mean_sensory + 1e-12)
    ratio_mem_sens = mean_memory    / (mean_sensory + 1e-12)
    return mean_sensory, mean_recurrent, mean_memory, ratio_rec_sens, ratio_mem_sens


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def analyse_one_model(model_path, n_episodes, steps_per_episode, obs_noise_std=0.0):
    """Full three-way current analysis for a single model."""
    model = load_rnn_model(model_path)
    W_sensory, W_recurrent, b_ih, b_hh, _ = get_lstm_weights(model)

    env = gym.make("CenterReachOut-v0")
    reach_env = env.unwrapped
    reach_env.obs_noise_std = float(obs_noise_std)

    observations, prev_hiddens, prev_cells = run_rollouts(
        model, env, n_episodes, steps_per_episode
    )
    env.close()

    C_sensory, C_recurrent = compute_gate_currents(
        W_sensory, W_recurrent, observations, prev_hiddens
    )
    C_retention, _ = compute_memory_current(
        W_sensory, W_recurrent, b_ih, b_hh,
        observations, prev_hiddens, prev_cells
    )
    return compute_ratios(C_sensory, C_recurrent, C_retention)


def analyse_across_seeds(model_paths, n_episodes, steps_per_episode, obs_noise_std=0.0):
    """Run analysis for each seed and return seed-averaged results."""
    all_ms, all_mr, all_mm = [], [], []
    all_rrs, all_rms       = [], []

    for path in model_paths:
        ms, mr, mm, rrs, rms = analyse_one_model(
            path, n_episodes, steps_per_episode, obs_noise_std
        )
        all_ms.append(ms);  all_mr.append(mr);  all_mm.append(mm)
        all_rrs.append(rrs); all_rms.append(rms)

    all_ms  = np.stack(all_ms)    # (n_seeds, hidden_dim)
    all_mr  = np.stack(all_mr)
    all_mm  = np.stack(all_mm)
    all_rrs = np.stack(all_rrs)
    all_rms = np.stack(all_rms)
    n       = len(model_paths)

    sem_rrs = all_rrs.std(axis=0) / np.sqrt(n) if n > 1 else None
    sem_rms = all_rms.std(axis=0) / np.sqrt(n) if n > 1 else None

    return (all_ms.mean(axis=0), all_mr.mean(axis=0), all_mm.mean(axis=0),
            all_rrs.mean(axis=0), all_rms.mean(axis=0),
            sem_rrs, sem_rms,
            all_rrs, all_rms)


def print_summary(noise, mean_sensory, mean_recurrent, mean_memory,
                  ratio_rec_sens, ratio_mem_sens, hidden_dim, sem_rrs=None):
    sem_str = f" ± {sem_rrs.mean():.4f} SEM" if sem_rrs is not None else ""
    print(
        f"  noise={noise:.2f} | "
        f"sensory={mean_sensory.mean():.4f}  "
        f"recurrent={mean_recurrent.mean():.4f}  "
        f"memory={mean_memory.mean():.4f}  "
        f"rec/sens={ratio_rec_sens.mean():.4f} ± {ratio_rec_sens.std():.4f}{sem_str}  "
        f"mem/sens={ratio_mem_sens.mean():.4f} ± {ratio_mem_sens.std():.4f}  "
        f"rec>sens: {(ratio_rec_sens>1).sum()}/{hidden_dim}  "
        f"mem>sens: {(ratio_mem_sens>1).sum()}/{hidden_dim}"
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_single(mean_sensory, mean_recurrent, mean_memory,
                ratio_rec_sens, ratio_mem_sens,
                hidden_dim, out_prefix, sem_rrs=None, n_seeds=1, noise=0.0):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    tag = f"noise={noise:.2f}, {n_seeds} seed(s)"

    # ── Row 0 ────────────────────────────────────────────────────────────────

    # [0,0] Recurrent / Sensory ratio histogram
    ax = axes[0, 0]
    ax.hist(ratio_rec_sens, bins=20, color="steelblue", edgecolor="white")
    ax.axvline(ratio_rec_sens.mean(), color="red",  linestyle="--",
               label=f"mean={ratio_rec_sens.mean():.3f}")
    ax.axvline(1.0, color="gray", linestyle=":", label="ratio=1")
    ax.set_xlabel("Recurrent / Sensory ratio")
    ax.set_ylabel("# neurons")
    ax.set_title(f"Recurrent vs Sensory ({tag})")
    ax.legend()

    # [0,1] Memory / Sensory ratio histogram
    ax = axes[0, 1]
    ax.hist(ratio_mem_sens, bins=20, color="darkorange", edgecolor="white")
    ax.axvline(ratio_mem_sens.mean(), color="red",  linestyle="--",
               label=f"mean={ratio_mem_sens.mean():.3f}")
    ax.axvline(1.0, color="gray", linestyle=":", label="ratio=1")
    ax.set_xlabel("Memory / Sensory ratio")
    ax.set_ylabel("# neurons")
    ax.set_title(f"Memory (cell state) vs Sensory ({tag})")
    ax.legend()

    # [0,2] Per-neuron bar chart: all three currents
    ax = axes[0, 2]
    order = np.argsort(mean_sensory)
    x = np.arange(hidden_dim)
    ax.bar(x, mean_sensory[order],   label="Sensory",   alpha=0.7, color="royalblue")
    ax.bar(x, mean_recurrent[order], label="Recurrent", alpha=0.7, color="tomato")
    ax.bar(x, mean_memory[order],    label="Memory",    alpha=0.7, color="darkorange")
    ax.set_xlabel("Neuron (sorted by sensory drive)")
    ax.set_ylabel("Mean |current|")
    ax.set_title(f"Per-neuron three-way drive ({tag})")
    ax.legend()

    # ── Row 1 ────────────────────────────────────────────────────────────────

    # [1,0] Sensory vs Recurrent scatter
    ax = axes[1, 0]
    sc = ax.scatter(mean_sensory, mean_recurrent, c=mean_memory,
                    cmap="Oranges", alpha=0.8, s=35)
    plt.colorbar(sc, ax=ax, label="Memory drive")
    lim = max(mean_sensory.max(), mean_recurrent.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="equal drive")
    ax.set_xlabel("Mean sensory drive")
    ax.set_ylabel("Mean recurrent drive")
    ax.set_title(f"Sensory vs Recurrent\n(color = memory, {tag})")
    ax.legend()

    # [1,1] Sensory vs Memory scatter
    ax = axes[1, 1]
    sc = ax.scatter(mean_sensory, mean_memory, c=mean_recurrent,
                    cmap="Blues", alpha=0.8, s=35)
    plt.colorbar(sc, ax=ax, label="Recurrent drive")
    lim = max(mean_sensory.max(), mean_memory.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="equal drive")
    ax.set_xlabel("Mean sensory drive")
    ax.set_ylabel("Mean memory (cell retention) drive")
    ax.set_title(f"Sensory vs Memory\n(color = recurrent, {tag})")
    ax.legend()

    # [1,2] Recurrent vs Memory scatter
    ax = axes[1, 2]
    sc = ax.scatter(mean_recurrent, mean_memory, c=mean_sensory,
                    cmap="Greens", alpha=0.8, s=35)
    plt.colorbar(sc, ax=ax, label="Sensory drive")
    lim = max(mean_recurrent.max(), mean_memory.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="equal drive")
    ax.set_xlabel("Mean recurrent drive")
    ax.set_ylabel("Mean memory (cell retention) drive")
    ax.set_title(f"Recurrent vs Memory\n(color = sensory, {tag})")
    ax.legend()

    plt.tight_layout()
    fig_path = out_prefix + "_dca.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved: {fig_path}")
    plt.show()


def plot_noise_comparison(noise_results, hidden_dim, out_prefix):
    """
    noise_results: list of
        (noise, mean_sensory, mean_recurrent, mean_memory,
         ratio_rec_sens, ratio_mem_sens, sem_rrs)
    """
    noise_levels = [r[0] for r in noise_results]
    n_noise      = len(noise_levels)
    cmap         = plt.cm.get_cmap("coolwarm", n_noise)
    colors       = [cmap(i) for i in range(n_noise)]

    fig = plt.figure(figsize=(18, 12))
    gs  = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

    # ── Row 0: rec/sens ratio histograms + trend ─────────────────────────────
    ax_hist = fig.add_subplot(gs[0, :2])
    for (noise, ms, mr, mm, rrs, rms, sem_rrs), color in zip(noise_results, colors):
        ax_hist.hist(rrs, bins=20, alpha=0.45, color=color,
                     label=f"noise={noise:.2f}  (mean={rrs.mean():.3f})",
                     edgecolor="none")
        ax_hist.axvline(rrs.mean(), color=color, linestyle="--", linewidth=1.2)
    ax_hist.axvline(1.0, color="black", linestyle=":", linewidth=1, label="ratio=1")
    ax_hist.set_xlabel("Recurrent / Sensory ratio")
    ax_hist.set_ylabel("# neurons")
    ax_hist.set_title("Recurrent/Sensory ratio distribution across noise levels")
    ax_hist.legend(fontsize=8)

    ax_trend = fig.add_subplot(gs[0, 2])
    mean_rrs = [r[4].mean() for r in noise_results]
    std_rrs  = [r[4].std()  for r in noise_results]
    sem_rrs_list = [r[6].mean() if r[6] is not None else 0 for r in noise_results]
    ax_trend.errorbar(noise_levels, mean_rrs, yerr=sem_rrs_list,
                      fmt="o-", color="steelblue", capsize=4, linewidth=1.5)
    ax_trend.fill_between(noise_levels,
                          np.array(mean_rrs) - np.array(std_rrs),
                          np.array(mean_rrs) + np.array(std_rrs),
                          alpha=0.15, color="steelblue", label="±1 std")
    ax_trend.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax_trend.set_xlabel("Observation noise std")
    ax_trend.set_ylabel("Mean recurrent/sensory ratio")
    ax_trend.set_title("Rec/Sens ratio vs noise")
    ax_trend.legend(fontsize=8)

    # ── Row 1: mem/sens ratio histograms + trend ─────────────────────────────
    ax_hist2 = fig.add_subplot(gs[1, :2])
    for (noise, ms, mr, mm, rrs, rms, sem_rrs), color in zip(noise_results, colors):
        ax_hist2.hist(rms, bins=20, alpha=0.45, color=color,
                      label=f"noise={noise:.2f}  (mean={rms.mean():.3f})",
                      edgecolor="none")
        ax_hist2.axvline(rms.mean(), color=color, linestyle="--", linewidth=1.2)
    ax_hist2.axvline(1.0, color="black", linestyle=":", linewidth=1, label="ratio=1")
    ax_hist2.set_xlabel("Memory / Sensory ratio")
    ax_hist2.set_ylabel("# neurons")
    ax_hist2.set_title("Memory/Sensory ratio distribution across noise levels")
    ax_hist2.legend(fontsize=8)

    ax_trend2 = fig.add_subplot(gs[1, 2])
    mean_rms = [r[5].mean() for r in noise_results]
    std_rms  = [r[5].std()  for r in noise_results]
    ax_trend2.plot(noise_levels, mean_rms, "o-", color="darkorange", linewidth=1.5)
    ax_trend2.fill_between(noise_levels,
                           np.array(mean_rms) - np.array(std_rms),
                           np.array(mean_rms) + np.array(std_rms),
                           alpha=0.15, color="darkorange", label="±1 std")
    ax_trend2.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax_trend2.set_xlabel("Observation noise std")
    ax_trend2.set_ylabel("Mean memory/sensory ratio")
    ax_trend2.set_title("Mem/Sens ratio vs noise")
    ax_trend2.legend(fontsize=8)

    # ── Row 2: per-neuron scatter at 3 highest noise levels ──────────────────
    scatter_slice  = noise_results[-3:] if len(noise_results) > 3 else noise_results
    scatter_colors = colors[-len(scatter_slice):] if len(noise_results) > 3 else colors
    for col, ((noise, ms, mr, mm, rrs, rms, sem_rrs), color) in \
            enumerate(zip(scatter_slice, scatter_colors)):
        ax = fig.add_subplot(gs[2, col])
        ax.scatter(ms, mr, alpha=0.5, s=20, color=color,  label="Recurrent")
        ax.scatter(ms, mm, alpha=0.5, s=20, color="darkorange", marker="^", label="Memory")
        lim = max(ms.max(), mr.max(), mm.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", linewidth=0.8)
        ax.set_xlabel("Sensory drive")
        ax.set_ylabel("Recurrent / Memory drive")
        ax.set_title(f"noise={noise:.2f}  rec/sens={rrs.mean():.3f}  mem/sens={rms.mean():.3f}")
        ax.legend(fontsize=7)

    fig_path = out_prefix + "_noise_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved: {fig_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Direct Current Analysis for LSTM policy.")

    parser.add_argument("--model",         default=None)
    parser.add_argument("--models",        nargs="+", default=None)
    parser.add_argument("--model-pattern", default=None,
                        help="Path with {seed} placeholder")
    parser.add_argument("--seeds",         nargs="+", type=int, default=None)

    parser.add_argument("--noise-levels",  nargs="+", type=float, default=None,
                        help="Observation noise std levels (default: 0 0.05 … 0.3). "
                             "Example: 0 0.05 0.1 0.15 0.2 0.25 0.3")
    parser.add_argument("--episodes",      type=int,   default=80)
    parser.add_argument("--steps",         type=int,   default=16)
    parser.add_argument("--out",           default=None)
    args = parser.parse_args()

    # ── Resolve model list ───────────────────────────────────────────────────
    if args.model_pattern and args.seeds:
        model_paths = [args.model_pattern.format(seed=s) for s in args.seeds]
    elif args.models:
        model_paths = args.models
    elif args.model:
        model_paths = [args.model]
    else:
        parser.error("Provide --model, --models, or --model-pattern + --seeds")

    missing = [p for p in model_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Model(s) not found:\n" + "\n".join(missing))

    out_prefix = args.out or os.path.splitext(model_paths[0])[0]
    os.makedirs(os.path.dirname(out_prefix) if os.path.dirname(out_prefix) else ".", exist_ok=True)

    noise_levels = args.noise_levels if args.noise_levels is not None else DEFAULT_NOISE_LEVELS
    n_seeds      = len(model_paths)

    # ── Run analysis for every noise level ──────────────────────────────────
    noise_results = []
    all_data      = {}

    for noise in noise_levels:
        print(f"\n{'='*60}")
        print(f"  Noise level: {noise:.2f}  ({n_seeds} seed(s), {args.episodes} episodes each)")
        print(f"{'='*60}")

        (ms, mr, mm,
         rrs, rms,
         sem_rrs, sem_rms,
         per_seed_rrs, per_seed_rms) = analyse_across_seeds(
            model_paths, args.episodes, args.steps, obs_noise_std=noise
        )
        hidden_dim = len(rrs)
        print_summary(noise, ms, mr, mm, rrs, rms, hidden_dim, sem_rrs)
        noise_results.append((noise, ms, mr, mm, rrs, rms, sem_rrs))
        all_data[noise] = {
            "mean_sensory":    ms,
            "mean_recurrent":  mr,
            "mean_memory":     mm,
            "ratio_rec_sens":  rrs,
            "ratio_mem_sens":  rms,
            "sem_rrs":         sem_rrs,
            "sem_rms":         sem_rms,
            "per_seed_rrs":    per_seed_rrs,
            "per_seed_rms":    per_seed_rms,
        }

    # ── Save ─────────────────────────────────────────────────────────────────
    npy_path = out_prefix + "_dca.npy"
    np.save(npy_path, all_data)
    print(f"\nAll results saved: {npy_path}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    noise, ms, mr, mm, rrs, rms, sem_rrs = noise_results[0]
    if len(noise_levels) == 1:
        plot_single(ms, mr, mm, rrs, rms, hidden_dim, out_prefix,
                    sem_rrs=sem_rrs, n_seeds=n_seeds, noise=noise)
    else:
        plot_noise_comparison(noise_results, hidden_dim, out_prefix)


if __name__ == "__main__":
    main()
