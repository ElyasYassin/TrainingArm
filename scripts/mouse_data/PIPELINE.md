# Pipeline reference — comparing trained RNN/MLP policies to mouse M1

**Internal implementation reference**, not the paper's Methods section — that is
`METHODS.md`. This is the file-, script- and cache-level account of how every
M1-vs-model number in this project is produced, including the failure modes and
the exact commands. Written
2026-09-07 against the current pipeline (model window, v2 reach screen).

Companion documents: `M1_MODEL_RESULTS.pdf` (the M1-vs-policy results),
`SIGNAL_ROTATION_RESULTS.pdf` (the same, extended to muscle output and sensory
feedback), `M1_ALIGNMENT_REPORT.md` (how the window defect was found — note its
*numbers* are v1 and superseded).

---

## 1. The comparison in one sentence

Take one physical time interval of one reach; read out five populations over it
— mouse M1, the two trained policies' hidden states, the muscle activations, and
the proprioceptive feedback; reduce each to the same low-dimensional
representation; compute the same five rotation metrics on each; and ask whether
the per-mouse values covary.

Everything below exists to make "one physical time interval" and "the same
representation" literally true, because the two places this project produced
wrong answers were both failures of exactly that.

---

## 2. Data and the reach set

Source (Welle Lab): `df_reaches.json` (978 reach attempts, 21 mice) and
`df_neural.json` (1,831 sorted units, 18 mice). See `DATA_README.md`.

The funnel:

| stage | count |
|---|---|
| all reach attempts | 978 |
| the 8 mice with behaviour + neural + OpenSim | **409** |
| passing the v2 manual quality screen | **213** |

**The quality screen.** `reachQuality_v2.csv`, two columns — `index` (the global
reach id) and `useData` (1 = keep). Built by `build_reach_quality_v2.py` by
merging Jesse's original ratings with Mazen's second-pass re-review of the M271
block; blank in the review column means "not re-reviewed", so the original stands.
Load with `reach_quality.load_quality()`, which returns v2 by default. Screening
is on reach and tracking quality, not task outcome — keep-rate is near-flat
across the four `behaviors` labels.

Report both variants. `all` = 409 reaches, `keep` = 213. The good-reach set is
the primary one; `all` exists so the effect of the screen stays visible.

---

## 3. The time window — the critical step

**The problem.** The reach is variable: median 0.35 s, p10–p90 ≈ 0.11–0.66 s, and
one M271 reach is 8.17 s. The OpenSim solve and therefore the policy inputs are
**fixed**: `start_time_kinematics` = 0.226667 s and `end_time_kinematics` =
0.560000 s, one unique value across all 524 files — exactly 50 frames at 150 fps,
i.e. ⅓ s from reach onset. Since `clip_duration − reach_duration` is a hard
constant, `start_time` *is* reach onset.

Originally M1 was windowed to the true reach `[reachInit, reachEnd]` while the
models spanned `[onset, onset + ⅓ s]`, and both were resampled to T=50. Two
populations were being compared across physical spans differing 0.3×–2× per
reach.

**The rule now.** Window everything to `[onset, onset + ⅓ s]`. Reach onset in
ephys seconds comes from the exact 150 fps key:

```
onset = reachMax_ephys + (reachInit − reachMax) / 150
```

This is `m1_alignment_fix._onset_ephys()`. Muscle and feedback need no correction
— the `.sto` already covers that interval.

**Control that it worked:** 20 of 25 RNN↔MLP correlations are numerically
identical before and after, since only M1 moved. The 5 that change are all in the
`extremes` scheme, which selects mice *by M1 value*.

**Known limitation.** The ⅓ s window is the OpenSim solve window, not the reach.
For 39% of reaches it ends before the reach does; for the median reach it includes
~80 ms of post-reach. The complementary test — trimming the *model* side to
`[onset, onset + reach_dur]` — is in `complementary_window_test.py`; it
re-contaminates both sides symmetrically and is not the default.

---

## 4. Building each population's trajectory

All five end as `(50, N)` arrays per reach, on the shared `TIMES` grid
(`np.linspace(-0.3, 0.3, 50)` — a label axis for jPCA, not real seconds).

| population | N | construction |
|---|---|---|
| **M1** | 48–265 | raw spikes from `df_neural.json`, re-binned at **10 ms** over the window, Gaussian smoothed **σ = 2 bins**, resampled to 50, **z-scored per unit** |
| **RNN / MLP** | 128 | policy run on the reach's kinematics; hidden states resampled to 50. **Not z-scored** |
| **Muscle** | 21 | `/forceset/*/activation` from `muscle_solution_{gid}.sto`, resampled to 50, z-scored per channel |
| **Feedback** | 12 | 6 `/jointset/*/value` + 6 `/speed`, same treatment |

Constants: `rotation_m1_rebuilt.py` — `FPS=150.0, BIN=0.010, SIG_BINS=2, T_FIXED=50`.

**Two inconsistencies to know about.**

1. M1, muscle and feedback are z-scored per channel; the policy hidden states are
   not. This predates the current work. It matters because z-scoring changes
   relative channel weighting, which is not a pure rescaling.
2. Muscle and feedback are excluded from the `/forceset/reserve_*` columns — those
   are residual torques the solver needs to close the dynamics, not physiology.

---

## 5. Reducing to a common representation

Per `rotation_metrics.analyse_data`:

1. **Condition selection.** `_select_best` keeps the **8 most rotational reaches**
   (`N_BEST=8`) by a jPCA-plane score. For most mice the filter therefore changes
   *which* 8 win rather than how many. Fewer than 3 reaches (`MIN_REACHES`) and
   the mouse is skipped.
2. **jPCA fit** on those conditions, `NUM_JPCS=4`, over `TSTART=-0.3` to
   `TEND=0.3`.
3. **`_jpca_preprocess(..., pca=True, num_pcs=6, subtract_cc_mean=True)`** — every
   population is reduced to the **same 6 PCs** regardless of its unit count. This
   is what makes M1's 48–265 units comparable to muscle's 21.
4. Metrics computed on that 6-D representation.

---

## 6. The five metrics

Let `X` be the preprocessed trajectories and `Xd` its per-condition finite
difference. `A` is the least-squares dynamics matrix (`Xd ≈ X Aᵀ`).

| metric | definition | reads |
|---|---|---|
| **Complex-eig** | Σ\|Im λ\| / Σ(\|Re λ\| + \|Im λ\|) of `A` | how rotational the fitted dynamics are |
| **Antisymmetry** | ‖A_skew‖² / (‖A_skew‖² + ‖A_sym‖²) | same, from the matrix decomposition |
| **R²_skew** | 1 − SSE(skew-symmetric fit) / SS(`Xd`) | how well a pure rotation explains the flow |
| **Tangling** | max over pairs of ‖Δv‖² / (‖Δx‖² + α·Var(X)), α=0.1 | Russo et al. — **high = incompatible** with a smooth autonomous dynamical system |
| **Circulation** | mean normalised angular sweep in the top jPCA plane | net rotation of the trajectories |

Orientation differs: for the first three and circulation, **high = more
rotational**; for tangling, **high = less clean flow**. Any figure combining them
must sign them to a common direction (see `m271_concordance_figure.py`).

**The four fitted-matrix metrics are scale-invariant** — ratios or R² values,
unaffected by a uniform rescaling of the derivative. **Tangling is not**: its
numerator carries velocity² and its denominator position², so it is the only
metric with physical units and the only one a wrong time base can corrupt
(section 9).

---

## 7. Data-point schemes

A correlation needs points. Five ways of making them from the same reaches:

| scheme | n (v2 keep) | one point is |
|---|---|---|
| `extremes` | 4 | a mouse — the 2 lowest + 2 highest **on M1** |
| `no_outlier` | 7 | a mouse, M271 dropped |
| `all8` | 8 | a mouse |
| `chunks10` | 18 | a block of 10 consecutive reaches |
| `chunks5` | 39 | a block of 5 |

Two things to hold onto. `extremes` selects **by M1 value**, so it is a different
set of mice for each metric and it moves when M1 moves. And the chunk points are
**not independent** — chunks from one mouse share that mouse's data, and **M271
supplies 46% of the `chunks5` points and 50% of `chunks10`**. Effective n is well
below nominal n; a mixed model with mouse as a random effect is the correct
analysis and has not yet been run.

---

## 8. Statistics

**Per-pair correlations.** Pearson and Spearman on each scheme × metric × pair.
Reported as r with p, starred at p < 0.05. With 5 schemes × 5 metrics × 2 M1
pairs = 50 tests per condition and no correction, **≈2.5 significant results are
expected by chance** — a raw count is not evidence.

**The granularity test — the primary discriminator.** Read a correlation across
all five schemes ordered by n. A real effect holds or strengthens as points are
added; a small-sample mirage is significant only where n is smallest and
collapses at `chunks5`. This distinguishes cells a headline count cannot:

- `R²_skew MLP↔M1`: −0.01 (n=7) → +0.18 (n=8) → +0.42 (n=18) → **+0.51, p=0.001
  (n=39)**, and survives dropping M271 (+0.44, p=0.046, n=21).
- `Circulation RNN↔M1`: significant at n=4, 7, 8 and 18, then **−0.04** at n=39.

**Paired within-mouse tests** where the question is an ordering rather than a
covariation — e.g. "is M1 less tangled than the MLP" is a sign test over the 8
mice, not a correlation. These are far more robust here, since they do not depend
on 8 points spanning a range.

**Permutation nulls** for joint statements about one mouse: shuffle mouse labels
inside the model systems, hold M1 fixed, recompute (`m271_concordance_test.py`).

**Leave-one-out.** M271 is a leverage point for almost everything. Any positive
result gets re-checked with it removed before it is believed.

---

## 9. Known artifacts, and the controls for them

**Tangling and the time base.** `rotation_metrics.py:166` computes **one scalar
`dt` for the whole pool** and applies it to every reach after each was resampled
to T=50 from its own duration. Reaches with different true durations therefore
get incommensurable velocity scales, and tangling — a max over cross-condition
pairs — reads exactly that mismatch. On the true-reach window, per-mouse M1
tangling tracks reach-duration **CV** at ρ = +0.98 and duration **median** at
ρ = +0.04. On the model window, where every reach spans ⅓ s, this drops to
ρ ≈ +0.10, ns. **Never quote a tangling number computed on a variable-length
window.** Scripts: `tangling_duration_figure.py`, `tangling_histogram.py`.

**Dimensionality and scale for tangling.** Both already controlled: `num_pcs=6`
matches dimensionality across populations, and the α·Var(X) denominator makes the
metric scale-invariant (unit-variance rescaling is a mathematical no-op —
verified, RNN and MLP identical to 1e-16). The ordering holds at k = 6, 9, 12 and
fails only at k = 3. Script: `tangling_dim_control.py`.

**Phase-plane rotation in feedback.** The feedback population stacks joint angles
with **their own derivatives**, which traces a circle by construction. Splitting
it inflates Circulation **5.2×** and R²_skew **8.6×** over either half alone.
Script: `feedback_construction_test.py`. This has not yet been checked on the
MyoSuite feedback signal, which is built the same way.

**Confounds on any per-mouse claim.** Three, each of which independently moves
M271 from the extreme to mid-pack: fit quality (`r2_full`; R²_skew correlates with
it at r = +0.99, and M271 has the lowest `r2_full` at 0.058), reach count (90 vs
3–28), and unit count (48, tied-fewest). Script: `m271_controls.py`.

**M1 is not reproducible run to run.** Identical reach set and code give M1
metric values differing in 4–5 of 8 mice, by up to **2× on tangling**, while RNN
and MLP reproduce bit-identically. Source unlocated — candidates are
`_select_best`, the jPCA fit, or the spike re-binning. **Consequence:** M1
ratios carry ~2× uncertainty, individual p ≈ 0.05 flips are not readable, and two
reports built at different times will not agree digit for digit. Paired counts
and large-gap orderings are unaffected.

**OpenSim convergence.** All 409 muscle solves report `success=false` /
`status=Maximum_Iterations_Exceeded` at 243–300 iterations. Muscle and feedback
are the optimiser's state when it ran out of iterations, not converged solutions.

---

## 10. The structural ceiling

The dataset has **one reach direction**. jPCA conventionally uses reach
directions as conditions; here the conditions are individual reaches that all go
the same way, so the reach-*specific* rotational variance is small and a
reach-shuffle null captures most of the absolute signal. Together with **n = 8
mice** for the per-mouse schemes, this is the limit of what the data can support,
and no amount of reprocessing changes it. The chunk schemes are the only place
with real power, and they are the place M271 dominates.

---

## 11. Reproducing

Environment: `conda run -n myosuite` for anything touching `rotation_metrics`,
jPCA or torch; the **base** env for the reportlab PDF builders.

```bash
cd scripts/mouse_data

# M1 on the model window + the metric caches  (delete aligned_*.pkl to force;
# keep traj_by_mouse_aligned.pkl, which is filter-independent)
rm -f aligned_permouse.pkl aligned_chunks_K*.pkl
conda run -n myosuite python m1_alignment_fix.py
conda run -n myosuite python alignment_summary_figure.py

# mouse-labelled correlation grids for that analysis
conda run -n myosuite python qc_labeled_figures.py aligned

# muscle + feedback as two more populations
conda run -n myosuite python build_signal_traj.py
conda run -n myosuite python signal_rotation_report.py
conda run -n myosuite python feedback_construction_test.py

# controls
conda run -n myosuite python tangling_dim_control.py
conda run -n myosuite python m271_controls.py
conda run -n myosuite python m271_concordance_test.py

# reports (base env)
python build_current_report.py      # -> M1_MODEL_RESULTS.pdf
python build_signal_report.py       # -> SIGNAL_ROTATION_RESULTS.pdf
```

**Every metric cache is loaded unconditionally if it exists.** Delete
`aligned_*.pkl`, `qc_*.pkl` or `signal_*.pkl` before a re-run or the script
silently replays old numbers under a new filter. This has caused real errors.

**The report builders read every number from JSON at build time and restate none
in prose.** That is deliberate: the two documents that went stale
(`REACH_QUALITY_REPORT.md`, `M1_ALIGNMENT_REPORT.md`) did so because their prose
carried numbers that the pipeline later changed.
