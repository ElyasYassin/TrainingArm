# Analysis Scripts

Five post-training analysis scripts for comparing MLP and RNN (LSTM) policies trained on the `CenterReachOut-v0` reaching task.

---

## `robustness.py`

Evaluates MLP and RNN policies across multiple random seeds and observation-noise levels. Produces publication-ready boxplots and noise-sweep line plots.

### Outputs

| File | Description |
|---|---|
| `robustness_multiseed_boxplots.svg` | Baseline (no noise) metrics across all seeds combined |
| `robustness_noise_sweep.svg` | Per-metric line plots across noise levels (mean ± SEM across seeds) |

### Metrics collected

- **Total Episode Reward** — cumulative reward per episode
- **Avg Muscle Activity** — mean absolute muscle activation per step
- **Palm Jerk** — sum of jerk magnitude over the episode
- **Final Reach Distance** — distance from palm to target at episode end
- **Path Straightness** — chord-to-arc ratio (1.0 = perfectly straight)

### Configuration

Edit the top of `robustness.py` before running:

```python
SEEDS            = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
MLP_CKPT_TEMPLATE = r"path\to\MLP-seed-{seed}-..._steps.zip"
RNN_CKPT_TEMPLATE = r"path\to\RNN-seed-{seed}-..._steps.zip"
NOISE_LEVELS     = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
NUM_EPISODES     = 100
```

### Usage

```bash
cd scripts && python robustness.py
```

The script auto-discovers which seeds have both MLP and RNN checkpoints present and skips missing ones. Welch t-test p-values are printed per seed and per noise level to stdout.

---

## `velocity_profile.py`

Collects and plots palm speed profiles for all 8 reach directions. Supports single-model inspection and multi-seed noise sweeps.

### Outputs

| File | Description |
|---|---|
| `figures_velocity/vel_01_Right.svg` … `vel_08_Down-right.svg` | Per-direction speed profile (mean ± SEM) |
| `figures_velocity/velocity_all_conditions.svg` | All 8 directions overlaid on one axes |
| `figures_velocity/vel_noise{N}_{MLP\|RNN}.svg` | Per-(noise, model) overlay (noise-sweep mode) |
| `figures_velocity/peak_speed_vs_noise.svg` | Mean peak speed vs noise level summary (noise-sweep mode) |

### Modes

#### Single model

```bash
python velocity_profile.py --model path/to/checkpoint.zip
```

#### Noise sweep — compare MLP vs RNN across seeds and noise levels

```bash
python velocity_profile.py \
    --mlp-template "checkpoints/MLP-seed-{seed}_10000000_steps.zip" \
    --rnn-template "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \
    --seeds 1 2 3 4 5 \
    --noise-levels 0.0 0.05 0.10 0.15 0.20 0.25 0.30
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--episodes` | 10 | Episodes per direction (per seed in sweep mode) |
| `--steps` | 16 | Max steps per episode |
| `--save-dir` | `figures_velocity` | Output folder |
| `--no-display` | off | Skip `plt.show()` for headless runs |
| `--raw` | off | Skip Savitzky-Golay smoothing |
| `--substep` | off | Record palm position after every MuJoCo integration step (~2 ms) instead of every action step (20 ms) for higher temporal resolution |

### Notes

- Targets are discovered by resetting the environment repeatedly until 8 unique `obj_pos` values are found, then sorted into compass order (right → counter-clockwise).
- The script auto-detects PPO vs RecurrentPPO from the checkpoint and manages LSTM state accordingly.
- Velocity at t=0 is always set to 0 (at rest before first action).

---

## `direct_current_analysis.py`

Decomposes the drive to each LSTM neuron into three sources — sensory input, recurrent activity, and cell-state memory — using the raw LSTM weight matrices. Optionally sweeps across observation-noise levels to see how each source changes under sensory degradation.

### Method

For each timestep t the following currents are computed:

| Source | Formula | Interpretation |
|---|---|---|
| **Sensory** | `mean_gates |W_ih · x_t|` | How strongly the current observation drives the hidden state |
| **Recurrent** | `mean_gates |W_hh · h_{t-1}|` | How strongly the previous hidden state drives the hidden state |
| **Memory (retention)** | `|f_t ⊙ c_{t-1}|` | How much of the previous cell state survives through the forget gate |

Ratios `recurrent/sensory` and `memory/sensory` are computed per neuron and summarized as histograms and scatter plots.

### Outputs

| File | Description |
|---|---|
| `<prefix>_dca.png` | 6-panel figure: ratio histograms, per-neuron bar chart, pairwise scatter plots (single noise level) |
| `<prefix>_noise_comparison.png` | 9-panel figure: ratio distributions and trends across all noise levels |
| `<prefix>_dca.npy` | All results saved as a NumPy `.npy` dict for downstream use |

### Usage

**Single model, no noise:**
```bash
python direct_current_analysis.py --model path/to/RNN-seed-1.zip --noise-levels 0
```

**Multiple seeds, default noise sweep (0 → 0.30):**
```bash
python direct_current_analysis.py \
    --model-pattern "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \
    --seeds 1 2 3 4 5
```

**Explicit noise levels:**
```bash
python direct_current_analysis.py \
    --model-pattern "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \
    --seeds 1 2 3 4 5 \
    --noise-levels 0 0.05 0.1 0.15 0.2 0.25 0.3
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--model` | — | Single checkpoint path |
| `--models` | — | Space-separated list of checkpoint paths |
| `--model-pattern` | — | Path template with `{seed}` placeholder |
| `--seeds` | — | Seed integers to expand into `--model-pattern` |
| `--noise-levels` | `0 0.05 … 0.30` | Observation noise std values to sweep |
| `--episodes` | 80 | Rollout episodes per model per noise level |
| `--steps` | 16 | Max steps per episode |
| `--out` | derived from first model path | Output file prefix |

### Notes

- Only `RecurrentPPO` checkpoints are supported; the script reads `lstm_actor.weight_ih_l0` and `lstm_actor.weight_hh_l0` directly from the policy state dict.
- PyTorch LSTM gate order is `[input, forget, cell, output]` — the forget gate occupies rows `[hidden_dim : 2*hidden_dim]` of the weight matrices.
- When multiple seeds are provided, per-neuron currents and ratios are averaged across seeds and SEM is reported.

---

## `trajectory_profile.py`

Collect and plot palm trajectory profiles for all 8 reach directions. Mirrors `velocity_profile.py` exactly in structure: single-model mode and multi-seed noise-sweep mode, with optional sub-step recording for smoother spatial curves.

### Outputs

| File | Description |
|---|---|
| `figures_trajectory/traj_01_Right.svg` … `traj_08_Down-right.svg` | Per-direction path: mean trajectory (viridis color = time), ±1 SD band, individual episode paths lightly in background |
| `figures_trajectory/traj_all_conditions.svg` | All 8 mean trajectories overlaid (single-model mode) |
| `figures_trajectory/traj_noise{N}_{MLP\|RNN}.svg` | All-directions overlay per (model, noise) — noise-sweep mode |
| `figures_trajectory/traj_compare_noise{N}.svg` | MLP vs RNN side-by-side at each noise level |
| `figures_trajectory/trajectory_summary_vs_noise.svg` | Endpoint error + path straightness vs noise, MLP vs RNN |

### Modes

#### Single model

```bash
python trajectory_profile.py --model path/to/checkpoint.zip
```

#### Noise sweep — compare MLP vs RNN across seeds and noise levels

```bash
python trajectory_profile.py \
    --mlp-template "checkpoints/MLP-seed-{seed}_10000000_steps.zip" \
    --rnn-template "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \
    --seeds 1 2 3 4 5 \
    --noise-levels 0.0 0.05 0.10 0.15 0.20 0.25 0.30
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--episodes` | 10 | Episodes per direction (per seed in sweep mode) |
| `--steps` | 16 | Max steps per episode |
| `--save-dir` | `figures_trajectory` | Output folder |
| `--no-display` | off | Skip `plt.show()` for headless runs |
| `--substep` | off | Record palm XYZ after every MuJoCo integration step (~2 ms) for smooth curves |
| `--view` | `xy` | Projection plane: `xy`, `xz`, or `yz` |

### Notes

- Mean path is drawn as a `LineCollection` colored by normalized time (viridis: purple = start, yellow = end) so trajectory direction is always visible without arrows.
- The ±1 SD band uses a scalar half-width = √(σx² + σy²) at each timestep, drawn as a symmetric envelope around the mean path.
- Individual episode paths are shown at 15% opacity as context.
- Target positions are marked with `X` (actual target) and `+` (ideal target from env, in sweep mode).
- Noise-sweep summary reports **endpoint error** (Euclidean distance from mean final palm position to target) and **path straightness** (chord/arc ratio, 1.0 = perfectly straight), both as mean ± SEM across seeds and directions.

---

## `muscle_profile.py`

Collects raw muscle activation traces from episode rollouts and produces one time-series figure per muscle (all 8 reach directions overlaid), plus grid overviews and heatmaps. The 32 muscles are the shoulder, elbow, and wrist actuators from the MyoArm model (intrinsic hand/finger muscles removed per Appendix D of the paper).

### Outputs

**Single-model mode:**

| File | Description |
|---|---|
| `figures_muscles/per_muscle/muscle_00_DELT1.svg` … `muscle_31_PQ.svg` | Per-muscle time-series: mean ± 1 SEM, all 8 directions as colored lines |
| `figures_muscles/muscle_grid.svg` | All 32 muscles in one 4×8 grid; spine color indicates anatomical group |
| `figures_muscles/muscle_heatmap_alldir.svg` | Muscles × time heatmap averaged over all directions |
| `figures_muscles/muscle_heatmap_per_dir.svg` | 8-row heatmap figure, one row per reach direction |
| `figures_muscles/dof_muscles_summary.svg` | 1×5 focused panel: one DoF-representative muscle per panel, all 8 directions overlaid |

**Noise-sweep mode (adds):**

| File | Description |
|---|---|
| `figures_muscles/muscle_noise_heatmaps_{MLP\|RNN}.svg` | Grid of heatmaps, one per noise level (averaged over seeds and directions) |
| `figures_muscles/muscle_grid_noise_{MLP\|RNN}.svg` | 32-panel grid; one colored line per noise level per muscle |

### Muscle groups and colors

| Group | Muscles | Spine color |
|---|---|---|
| Shoulder | DELT1-3, SUPSP, INFSP, SUBSC, TMIN, TMAJ, PECM1-3, LAT1-3, CORB | Blue |
| Elbow | TRIlong, TRIlat, TRImed, ANC, SUP, BIClong, BICshort, BRA, BRD | Red |
| Wrist | ECRL, ECRB, ECU, FCR, FCU, PL, PT, PQ | Green |

### Modes

#### Single model
```bash
python muscle_profile.py --model path/to/checkpoint.zip
```

#### Noise sweep — compare MLP vs RNN across seeds and noise levels
```bash
python muscle_profile.py \
    --mlp-template "checkpoints/MLP-seed-{seed}_10000000_steps.zip" \
    --rnn-template "checkpoints/RNN-seed-{seed}_10000000_steps.zip" \
    --seeds 1 2 3 4 5 \
    --noise-levels 0.0 0.05 0.10 0.15 0.20 0.25 0.30
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--episodes` | 10 | Episodes per direction (per seed in sweep mode) |
| `--steps` | 16 | Max steps per episode |
| `--save-dir` | `figures_muscles` | Output folder |
| `--no-display` | off | Skip `plt.show()` for headless runs |
| `--substep` | off | Record activations at every MuJoCo integration step (~2 ms) |
| `--muscles` | `DELT1 DELT2 INFSP BIClong FCR` | Space-separated muscle names for the focused DoF summary figure; defaults to the five DoF-representative muscles |

### DoF-representative muscles

The `DOF_MUSCLES` constant selects one muscle per arm degree of freedom for a focused summary figure:

| Muscle | DoF |
|---|---|
| `DELT1` | Shoulder flexion / extension |
| `DELT2` | Shoulder abduction / adduction |
| `INFSP` | Shoulder internal / external rotation |
| `BIClong` | Elbow flexion / extension |
| `FCR` | Wrist flexion / extension |

`dof_muscles_summary.svg` always uses this set unless `--muscles` overrides it. To substitute different muscles:

```bash
python muscle_profile.py --model path/to/checkpoint.zip --muscles DELT1 TRIlong BIClong FCR ECU
```

### Notes

- Muscle names are resolved at runtime from `sim.model.actuator_names`; the script falls back to the hardcoded 32-name list from `myoarm_assets.xml` if runtime access fails.
- Individual muscle SVGs are saved into `per_muscle/` subdirectory to avoid cluttering the main output folder.
- In noise-sweep mode, activations are pooled across all seeds and all 8 directions before averaging, so the heatmap and grid show the population-average response to each noise level.
- `dof_muscles_summary.svg` is produced in both single-model and noise-sweep modes; in noise-sweep mode it reflects the no-noise baseline (`σ=0`) condition.

---

## `jpca_analysis.py`

Collects hidden-state and kinematic data from trained MLP and RNN policies, fits jPCA to each data type, computes rotation quality metrics, and saves phase-plane plots and summary bar charts.

### Data types collected

| Type | Source | Dimensionality |
|---|---|---|
| `neural` | RNN: LSTM hidden state `h_t` flattened across layers; MLP: post-Tanh activations of both hidden layers read from `model.policy.activations` | 128–256 |
| `muscle` | `env.obs_dict["act"]` | 32 |
| `kinematics` | `hand_qpos` + `hand_qvel` + `actuator_length` + `actuator_velocity` | ~114 |

Each data type is analyzed independently: episodes are averaged per reach direction, then all 8 condition trajectories are fed to jPCA.

### Outputs

| File | Description |
|---|---|
| `jpca_<dtype>_<model>_seed<s>_plane<p>.svg` | Phase plane for one jPCA plane; trajectories colored by time (viridis), arrows show rotation direction, dots mark episode start |
| `rotation_summary.svg` | Bar chart of mean rotation score ± SEM across seeds, MLP vs RNN, one panel per data type |
| `component_scores_<dtype>.svg` | 8-panel (2×4) breakdown of all rotation metrics per data type |

### Rotation metrics

The 8 tracked component scores (each averaged across seeds and plotted in `component_scores_<dtype>.svg`):

| Metric | Description |
|---|---|
| `aspect` | √(λ_min/λ_max) of plane trajectory covariance, averaged across both jPCA planes — 1 = circle, 0 = line |
| `monotonicity` | Fraction of timesteps rotating in the dominant direction (CW or CCW), pooled across all conditions and both planes |
| `speed_consistency` | 1/(1+CV) of instantaneous angular speed \|ω\| pooled across both planes — 1 = constant speed |
| `tangentiality` | Mean \|sin(φ)\| pooled across both planes, where φ = angle between state vector and velocity — 1 = perfectly tangential |
| `pca_var_ratio` | Fraction of total data variance captured by the top-6 PCs used as jPCA input |
| `r2_skew` | R² of the skew-symmetric (rotational) fit: Ẋ ≈ M_skew · X |
| `r2_full` | R² of the unconstrained linear fit: Ẋ ≈ M_full · X |
| `rgr` | **Rotational Goodness-of-Fit Ratio** — R²(M_skew) / R²(M_full); fraction of predictable dynamics that are rotational |

The headline score used in `rotation_summary.svg`:

| Metric | Description |
|---|---|
| `rotation_score` | **Headline.** `aspect × monotonicity × speed_consistency × tangentiality × mean_omega × var_ratio`, pooled across both jPCA planes |

#### Composite rotation score — detailed formula

```
rotation_score = aspect × monotonicity × speed_consistency × tangentiality × mean_omega × var_ratio
```

All six factors are pooled across all conditions and both jPCA planes before multiplying (`aspect` is averaged per-plane first, then the two plane values are averaged; all other metrics pool raw per-timestep values across both planes).

| Component | Formula | Intuition |
|---|---|---|
| **Aspect** | √(λ_min / λ_max), averaged across planes | Eigenvalues of the per-plane trajectory covariance matrix. 1 = perfect circle, 0 = flat line. |
| **Monotonicity** | fraction of steps where sign(ω_t) == dominant sign | How consistently the trajectory orbits in one direction. 1 = never reverses. |
| **Speed consistency** | 1 / (1 + CV(\|ω\|)), CV = σ/μ | Coefficient of variation of instantaneous angular speed. 1 = perfectly uniform. |
| **Tangentiality** | mean \|sin(φ)\| | φ = angle between state vector X and velocity V (central difference). 1 when V ⊥ X (pure orbital motion). |
| **Mean ω** | mean \|ω\| (rad/s) pooled across both planes | Average angular frequency. Used in `rotation_score` only — not a tracked component. |
| **Var ratio** | (jPCA variance plane 1 + plane 2) / total data variance | Fraction of total population variance explained by the two jPCA planes. Used in `rotation_score` only — not a tracked component. |

The multiplicative structure means all properties must be simultaneously present for a high score.

### Configuration

Edit the top of `jpca_analysis.py` before running:

```python
SEEDS             = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
MLP_CKPT_TEMPLATE = r"path\to\MLP-seed-{seed}-..._steps.zip"
RNN_CKPT_TEMPLATE = r"path\to\RNN-seed-{seed}-..._steps.zip"
NUM_SAMPLES       = 10     # episodes averaged per condition per seed
STEPS             = 16     # max steps per episode
NUM_JPCS          = 4      # jPCA components (= 2 planes)
TSTART, TEND      = 0.0, 0.30   # fit window (seconds)
```

### Usage

```bash
cd scripts && python jpca_analysis.py [options]
```

```bash
# Run seeds 1-5 for both models
python jpca_analysis.py --seeds 1 2 3 4 5

# Different seed sets per model
python jpca_analysis.py --mlp-seeds 1 2 3 4 5 --rnn-seeds 1 2 3 4 5 6 7 8 9 10

# Skip MLP entirely
python jpca_analysis.py --rnn-seeds 1 2 3 4 5 6 7 8 9 10 --mlp-seeds
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--seeds` | `SEEDS` config | Seeds to run for both models |
| `--mlp-seeds` | inherits `--seeds` | Seeds for MLP only; pass empty to skip MLP |
| `--rnn-seeds` | inherits `--seeds` | Seeds for RNN only; pass empty to skip RNN |

### Notes

- Missing checkpoints are skipped automatically; the script continues with whatever seeds are present.
- MLP neural activations are read from `model.policy.activations` (populated during `model.predict()` by the custom `ActorCriticPolicy.get_distribution()`), so no hooks are registered or removed.
- jPCA is fit over the window `[TSTART, TEND]` seconds; the default `0.0–0.30 s` covers the full 16-step (320 ms) episode. Narrowing the window to the movement phase (e.g. `0.02–0.20 s`) can improve rotation signal.
- The `muscle` data type is expected to show weak rotation scores relative to `neural` — this is the central claim of the paper.

---

## Dependencies

All six scripts require:

```
stable-baselines3
sb3-contrib          # RecurrentPPO
myosuite             # custom fork — see CLAUDE.md
gym
numpy
scipy
matplotlib
jPCA                 # jpca_analysis.py only
```
