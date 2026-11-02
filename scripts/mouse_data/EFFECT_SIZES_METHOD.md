# How the M1 effect sizes were computed

Record of the effect-size work of 2026-09-07 to 09-11: what every
`report_effect_sizes_*` / `report_metric_effect_sizes*` figure measures, how the
numbers were produced, which versions are superseded and why, and the controls
that decide what the numbers mean. Upstream steps (time window, trajectories,
metric definitions) are in `PIPELINE.md` and `METHODS.md` and are not repeated.

Numbers quoted here are from the JSON files as of 2026-09-11. The JSON is the
source of truth; re-read it rather than copying from this page.

---

## 1. The question every effect size answers

> Across mice (or blocks of reaches), does a system whose trajectories score
> high on rotation metric *X* come from a mouse whose M1 also scores high on *X*?

One effect size = **Pearson r between M1's metric and one system's metric**,
across points that are mice or reach blocks. The systems are:

| system | what it is | n instances |
|---|---|---|
| GRU + linear (`gru_linear`) | GRU hidden state, linear readout | 20 seeds |
| vanilla RNN (`pure_rnn`) | tanh RNN hidden state, linear readout | 20 seeds |
| feedforward (`mlp`) | 2nd hidden layer of a per-timestep MLP | 20 seeds |
| sensory input (`feedback`) | joint angles + angular velocities (network input) | 1 |
| muscle activity (`muscle`) | OpenSim activations (network target) | 1 |

Networks map kinematics to muscle activity and were trained on the reach data
(`arch_common.py`); the 20 seeds are listed in `arch_seeds.json`.

**Excluded by design, not by result:**
- `rnn` (GRU + MLP head) — its readout is itself an MLP, so a difference from the
  feedforward model could come from the head rather than from recurrence.
- Antisymmetry and Complex-eig — both are read off the fitted dynamics matrix and
  collapse when `r2_full` is near zero. Only **R2_skew, Tangling and Circulation**
  are reported.

Common to every scheme: 8 mice, v2 reach screen (`reach_quality.keep_gids()`),
model window (reach onset + 1/3 s), and trajectories from
`traj_by_mouse_aligned.pkl` (M1, key `m1_new`), `traj_seeds.pkl` (networks) and
`traj_signals.pkl` (signals). Every metric comes from
`rotation_metrics.analyse_data(group, TIMES)`.

---

## 2. Matched reaches, no selection

`analyse_data` keeps the `N_BEST = 8` most rotational conditions (`_select_best`)
whenever it is handed more than 8. Because it runs **separately for each system**,
M1 and a network would be scored on *different* reaches, each chosen for being
rotational. That biases the correlation upward.

**Rule used everywhere below:** every group passed to `analyse_data` holds
**≤ 8 reaches, identical for M1, both signals and all 60 networks**, so no
selection ever runs.

The original `all8` / `best8` scheme broke this rule, and so did
`seed_granularity_figure.py` for its per-mouse and chunks10 columns. Its output
is kept as `report_metric_effect_sizes_granularity_SUPERSEDED_BUGGY.*`.
`permouse_estimator_compare.py` quantifies the difference (section 4).

---

## 3. Sampling schemes (what a point is)

| scheme | point | n | notes |
|---|---|---|---|
| `extremes` | a mouse, the 2 lowest + 2 highest **on M1** | 4 | selects on the y variable, so r is **inflated by construction**. Kept only because it appears in circulated figures. Not evidence. |
| `per-mouse` | a mouse, random 8-reach subsets | 8 | 25 draws (`N_DRAW=25`, `DRAW_SEED=0`). Mice with ≤ 8 kept reaches use all of them. |
| `chunks8` | 8 consecutive kept reaches | 23 | drops M159 and M164 (too few reaches) |
| `chunks5` | 5 consecutive kept reaches | 39 | drops M159 |
| `chunks3` | 3 consecutive kept reaches | 69 | the only scheme with all 8 mice and uniform `nj = 2`; M271 supplies 30 of 69 |

Single reaches are impossible: jPCA needs ≥ 3 conditions.

`analyse_data` sets `nj = (min(4, D, n_cond - 1) // 2) * 2`. In `per-mouse`, M159
(3 reaches) is therefore fitted with nj = 2 and the other seven mice with nj = 4.
`chunks3` is the only scheme where every point is measured identically.

**Chunk points are not independent.** Blocks from one mouse share that mouse's
recording and its metric level. The within-mouse statistics in section 6 exist to
handle this.

---

## 4. Estimating a mouse's value: three estimators

For the draw-based schemes (`per-mouse`, `extremes`), there are three ways to turn
25 draws into one correlation. Compared in `permouse_estimator_compare.py` →
`permouse_estimator_compare.json`:

| estimator | procedure | status |
|---|---|---|
| `best8` | pass all reaches, `_select_best` picks 8 per system | **rejected**: per-system selection |
| `draw` | per draw, r across mice on identical reaches; per seed, take the **median r over draws** | used by `seed_correlation.py`, `effect_size_figure.py`, `granularity_full.py` |
| `average` | per mouse and system, **average the metric over the 25 draws**; then one r across the 8 mice | **current**: `averaged_effect_figures.py` |

`average` is preferred for two reasons. It has no selection, and averaging reduces
the per-mouse measurement noise that attenuates r (regression dilution). On
R2_skew, GRU + linear goes from +0.34 (best8) to +0.38 (draw) to +0.56 (average).

The chunk schemes have no draw dimension, so their numbers are the same under
every estimator.

---

## 5. From per-seed r to the plotted interval

### Networks (circles in the forest plots)

1. For each seed, compute r(M1 metric, network metric) across the points. Under
   `draw`, take the median over draws; under `average`, compute a single r.
2. This gives 20 values per architecture × metric.
3. Plot the **mean of the 20**, with a 95% CI of mean ± t₀.₉₇₅,₁₉ · sd/√20.
4. p is a one-sample t-test of the 20 values against 0. A Wilcoxon signed-rank p
   is also stored in `seed_correlation.json`.

> **What this interval is.** It is the spread over **training runs with the mice
> held fixed**. It answers "does the typical trained network correlate with M1
> on these 8 mice?". It does **not** answer "would this hold in new mice?".
> With 8 mice, an animal-level interval on any single r is roughly ±0.6.
> Tight network CIs such as R2_skew GRU + linear [+0.49, +0.62] should not be
> read as animal-level precision.

### Raw signals (squares)

Each signal has one series, so there is no spread over seeds:

- `draw` estimator: mean and 95% t-interval **over the 25 draws** (same caveat:
  this is spread over reach subsets, not over animals).
- `average` estimator and chunk schemes: a single r with a **Fisher-z 95% CI**,
  tanh(atanh r ± 1.96/√(n−3)), and the ordinary Pearson p. This *is* an
  across-point interval, which is why the signal intervals are so much wider than
  the network ones.

So in panel B, **network and signal intervals do not measure the same kind of
uncertainty.** A network sitting above a signal's point estimate does not mean
the network beats the signal at the animal level.

Colouring: filled/coloured = p < 0.05 **uncorrected**; hollow grey = not
significant. Each figure makes 9 network tests plus 6 signal tests.

---

## 6. Controls applied to the effect sizes

### 6a. Fit quality (partial correlation)

R2_skew correlates with `r2_full` at r ≈ +0.97 to +0.99, so a "rotation"
correlation can be nothing more than "a linear dynamical model fits both
systems". Control:

    partial r = r(M1_x, NET_x | M1_r2_full, NET_r2_full)

computed per seed by regressing both covariates out of each side, then tested
across the 20 seeds. Scripts: `tangling_control.py` (per-mouse, averaged, with
all metrics computed on the same draws), `rotation_strength_partial.py` (per
scheme, including within-mouse versions), and `chunks3_analysis.py`.

Result, per-mouse averaged (`tangling_control.json`):

| | raw r | partial r | seeds > 0 |
|---|---|---|---|
| R2_skew, GRU + linear | +0.56 | −0.12 | 7/20 |
| R2_skew, vanilla RNN | +0.33 | −0.13 | 7/20 |
| R2_skew, feedforward | +0.20 | −0.26 | 0/20 |
| Tangling, GRU + linear | +0.28 | +0.23 | 18/20 |
| Tangling, vanilla RNN | +0.35 | +0.31 | 20/20 |
| Tangling, feedforward | +0.10 | +0.30 | 19/20 |

**The R2_skew correlation with M1 is almost entirely fit quality; Tangling's is
not.** Any R2_skew effect size must be shown next to its partial.

### 6b. Mouse structure (`chunks3_analysis.py`)

For the 69 chunks3 blocks, each system gets four numbers:

- **raw**: r across all 69 blocks.
- **within**: r after subtracting each mouse's mean from both sides (M159 has one
  block and becomes NaN).
- **perm p**: M1 values are shuffled **within mouse** 2,000 times with mouse
  structure kept, and |r_null| ≥ |r_obs| is counted. For networks this is done
  per seed; `frac_perm_sig` is the share of seeds with perm p < 0.05.
- **partial**: as in 6a.

Result (`chunks3_analysis.json`): network raw r values are small (−0.02 to
+0.19). **No network passes the within-mouse permutation test in more than 5% of
seeds**, which is what chance predicts. The signals are also null
(see `report_signals_vs_m1_only.png`).

### 6c. Granularity

A real effect should hold or grow as points are added
(per-mouse → chunks8 → chunks5 → chunks3). Averaged-estimator network means,
from `averaged_effects.json` and `chunks3_analysis.json`:

| | per-mouse (8) | chunks8 (23) | chunks5 (39) | chunks3 (69) |
|---|---|---|---|---|
| R2_skew GRU+lin / RNN / FF | +.56 / +.33 / +.20 | +.24 / +.25 / +.48 | +.36 / +.27 / +.48 | +.12 / +.11 / +.19 |
| Tangling GRU+lin / RNN / FF | +.28 / +.35 / +.10 | +.12 / +.20 / +.13 | +.04 / +.04 / +.01 | +.03 / +.08 / .00 |
| Circulation GRU+lin / RNN / FF | +.15 / +.24 / +.46 | +.26 / +.27 / +.29 | +.19 / +.27 / +.21 | −.02 / .00 / +.04 |

None of the three metrics holds up to chunks3. The finer schemes are noisier per
point, which attenuates r, and M271 dominates them, so this table cannot rule
effects in or out on its own. It is one reason the per-mouse numbers should not be
presented without the controls in 6a and 6b.

---

## 7. Figure → script → data map

| figure (in `figures_mouse_ephys/`) | script | estimator | reads | status |
|---|---|---|---|---|
| `report_metric_effect_sizes.*` | `effect_size_figure.py` | draw | `seed_correlation.json`, `signal_vs_network_r2skew.json` | superseded by `_avg`; kept for circulated decks |
| `report_metric_effect_sizes_granularity_SUPERSEDED_BUGGY.*` | `seed_granularity_figure.py` | selection bug | — | **do not use** |
| `report_effect_sizes_{extremes,per-mouse,chunks8,chunks5}.*` + `report_scatter_*` | `granularity_full.py` | draw | writes `granularity_full.pkl/.json` | superseded for per-mouse/extremes; chunk columns unchanged |
| `report_effect_sizes_chunks3.*` | `granularity_effect_figures.py` | draw | own cache | superseded by `chunks3_analysis.py` |
| `report_effect_sizes_{scheme}_avg.*` | `averaged_effect_figures.py` | **average** | `granularity_full.pkl` → `averaged_effects.json` | **current** |
| `report_chunks3_scatter.*` | `chunks3_analysis.py` | — | `chunks3_points.pkl` → `chunks3_analysis.json` | **current**, including within-mouse and permutation |
| `report_signal_vs_m1_permouse.*` | `signal_vs_m1_scatter.py` | average | `granularity_full.pkl` | scatter behind the per-mouse numbers |
| `report_signals_vs_m1_only.*` | `signals_vs_m1_only.py` | average + chunks3 | `granularity_full.pkl`, `chunks3_points.pkl` | signals only |

Related: `perf_vs_m1_sweep.py` (does network performance predict M1 similarity?
6 definitions × 4 outcomes × 3 architectures, Benjamini–Hochberg across the whole
sweep) and `composite_rank_figure.py` (mean of the three per-seed r values; the
three metrics do not correlate with each other across seeds, so the composite
is not a coherent quantity).

### Reproducing

```bash
cd scripts/mouse_data
# network hidden states for all seeds (cached in traj_seeds.pkl)
conda run -n myosuite python seed_correlation.py
conda run -n myosuite python signal_vs_network_r2skew.py
# raw per-point metrics for every scheme; --rebuild deletes granularity_full.pkl
conda run -n myosuite python granularity_full.py --rebuild
python averaged_effect_figures.py              # current effect sizes
conda run -n myosuite python chunks3_points.py
python chunks3_analysis.py
conda run -n myosuite python tangling_control.py
conda run -n myosuite python permouse_estimator_compare.py
```

Caches load unconditionally if present: `traj_seeds.pkl`, `granularity_full.pkl`
and `chunks3_points.pkl`. Delete them, or pass `--rebuild`, after changing the
reach screen, the window, or the networks. The M1 path is not bit-reproducible
across runs (`PIPELINE.md` section 9), so individual p ≈ 0.05 results can flip on
recomputation.

---

## 8. How to report these

1. Use the `average` estimator. Always show R2_skew with its fit-quality partial.
2. Describe network CIs as spread across trained networks with the mice fixed,
   never as animal-level uncertainty.
3. The one effect that survives the fit-quality control at the per-mouse level is
   **Tangling** (partial +0.23 to +0.31, 18–20/20 seeds). It does not survive
   granularity (≈ 0 at chunks5 and chunks3) or the within-mouse permutation.
4. Nothing here is corrected across metrics × architectures × schemes. Only
   `perf_vs_m1_sweep.py` applies Benjamini–Hochberg.
