# Rotation estimators and the M1↔model comparisons

Written 2026-09-25. Companion to `METHODS.md`, which documents the original
pipeline. This file covers two things that document does not: the **second
rotation estimator** introduced here and how it differs from the first, and the
**M1↔model comparison battery** — what was tested, at which grain, with which
controls, and what each one returned.

Read `METHODS.md` first for the task, the recordings, the reach screen, the
musculoskeletal simulation, the networks and the temporal alignment. Nothing
about those changed.

---

## 1. Two estimators of "how much does this system rotate"

Both are in the repository and they **do not agree**, so every number must state
which one produced it.

### A — across-condition estimator (the original)

`granularity_full.py`, `rotation_metrics.analyse_data`.

Draw 8 reaches at random from a mouse, treat them as the conditions of one jPCA
fit, score the block, repeat 25 times, average. Rotation means **structure
shared across a mouse's reaches**: the plane is the one in which those reaches
rotate *together*.

- number of jPCA planes depends on the condition count,
  `nj = (min(4, D, len-1)//2)*2`, so a mouse with ≥ 8 passing reaches gets nj=4
  while M159 (3 reaches) gets nj=2 — **they are not measured the same way**
- a mouse contributes subsets of 8, so M271's 90 reaches are never all used
- five metrics: `r2_skew`, `eigscore`, `antisym`, `circ`, `tangling`

### B — per-reach estimator (introduced here)

`reach_all_metrics.py` (`reach_metrics`), aggregated by
`permouse_from_reaches.py`.

Score every reach on its own, then take the **median over that mouse's reaches**,
keeping the s.e.m. Rotation means **structure within a single reach**.

Per reach: z-score each unit within the reach → PCA to 6 components → fit the
dynamics matrix **A** from the trajectory to its own derivative
(`X = P[:-1]`, `Xd = diff(P)`, undivided differences, matching `analyse_data`).
Then

| metric | definition |
|---|---|
| `r2_skew` | `1 − ‖Xd − X·M_skewᵀ‖² / SS`, `M_skew` from jPCA's own `skew_sym_regress` |
| `r2_full` | same with the unconstrained least-squares fit — carried as **fit quality**, used as a covariate |
| `antisym` | `‖A_asym‖² / (‖A_asym‖² + ‖A_sym‖²)` |
| `eigscore` | `Σ|Im λ| / Σ(|Re λ| + |Im λ|)` over A's eigenvalues |
| `circ` | mean \|angular velocity\| about the origin in the top-2 PC plane |
| `tangling` | max `‖ẋᵢ − ẋⱼ‖² / (‖xᵢ − xⱼ‖² + α·var)`, α = 0.1, in 6 PCs |

`circ` and `tangling` are identical in definition to A. The other three are a
**different estimator of the same idea**, not A at a finer grain: the PCs are the
reach's own, and there is no cross-condition mean to subtract (with one condition
that subtraction would zero the trajectory).

What B buys: every reach measured identically (no nj mismatch), every reach used,
all 8 mice admissible, and a per-mouse s.e.m. that means something. What it costs:
it cannot see rotation that exists only *across* reaches, which is what jPCA was
built to find.

### The two disagree

For M1 circulation on the six mice with ≥ 8 reaches, the per-mouse orderings
produced by A and B correlate at **Spearman −0.03, Pearson −0.66** — nearly
reversed. M97 is the most rotational mouse under A and the least under B. The
metric formula is identical; only the plane differs (shared across 8 reaches vs
each reach's own). **"Which mouse rotates most in M1" has no estimator-independent
answer in this dataset.**

### Normalisation

Per-unit z-scoring within a reach precedes PCA by default (`NORMALIZE = True`).
Turning it off (`--raw`) is **not symmetric**: M1 arrives from
`traj_by_mouse_aligned.pkl` already z-scored per neuron (verified: per-unit mean
0.000, s.d. 1.000), while hidden states (s.d. 0.015–0.9) and kinematics
(s.d. up to 8.1) are raw. Without it, every structure disappears — 0/80 networks
significant in any metric × architecture cell, against 16 with it. Both variants
are on disk; normalisation stays on.

---

## 2. The comparison battery

Each row is a distinct question, not a re-slice. Every one carries a positive
control computed by the same code on the same reaches.

| grain | unit of analysis | script | result |
|---|---|---|---|
| reach, within mouse | 203 reaches | `arch_link_reach_corr.py`, `reach_all_metrics.py` | **null** vs M1 (3/48, 8/120 significant = chance) |
| reach, within mouse, all 80 networks | 203 reaches × 80 | `reach_seeds_link.py` | **null**, 0/20 seeds in nearly every cell |
| chunk (3 reaches), within mouse | 4–30 blocks/mouse | `m1_permouse_grain.py` | **null** |
| mouse level / rank | 8 mice | `level_story.py`, `level_story_reaches.py` | **null**, ρ ≤ 0.26, exact p ≥ 0.43 |
| extreme reaches | top/bottom quartile overlap | `topk_overlap.py` | **null** vs M1 (0.54–1.17× chance); **2.0–2.4× chance vs kinematics** |
| per-mouse consistency | rank gap per mouse | `mouse_consistency.py` | no mouse better than chance; M49 and M164 systematically misplaced by ±3 ranks |
| rotation time course | 49 timepoints × reach | `rotation_timecourse.py` | **null** vs M1; **+0.4 to +0.8 vs kinematics** |
| trial-averaged trajectory | 1 trajectory/mouse | `shared_rotation_figure.py` | **positive — see §4** |

### Positive controls that worked

Without these the nulls would be uninterpretable.

- **architecture ↔ architecture**, per reach: circulation +0.22 to +0.71 across
  all six pairs, 6/6 mice
- **model ↔ kinematics**, per reach: circulation 20/20 seeds significant,
  Stouffer Z 3.4–9.6
- **model ↔ kinematics**, time course: per-reach ω(t) correlation +0.40 to +0.83

The same machinery that resolves ρ ≈ +0.5 against kinematics and ρ ≈ +0.2 between
networks returns ≈ 0 against M1.

---

## 3. Mandatory controls

Each of these killed something that looked like a result.

1. **Leave-one-mouse-out jackknife** (`seed_robustness.py`). The per-seed
   across-mouse R2_skew correlation drops from +0.56 to +0.20 (GRU+linear) and
   +0.33 to +0.10 (vanilla RNN) when **M159 alone** is removed, in every seed.
   Dropping any other mouse leaves it or raises it.
2. **Fit-quality partial.** Partialling `r2_full` out of both sides **flips the
   sign** of R2_skew in all three architectures: +0.56 → −0.12, +0.33 → −0.13,
   +0.20 → −0.26. What the raw correlation tracked was how well a linear
   dynamical fit works at all.
3. **Per-seed reporting, never seed-averaged alone.** 20 seeds share the same
   mice, so they are 20 looks at one experiment, not 20 experiments. Collapsing
   the model side **before** testing is what makes a single test possible;
   reporting the best of 180 (metric × architecture × seed) does not.
4. **Matched uncertainty on both sides.** M1's rank uncertainty comes from a
   bootstrap over its own reaches, the models' from seed spread. An earlier
   figure drew M1's reach-draw spread against draw-averaged model values, making
   M1 look noisy and the models exact.
5. **Null must preserve dependence.** In `mouse_consistency.py` permuting each
   network's ranks independently gives an absurdly tight null (every p collapses
   to 0 or 1) because networks agree with each other. The correct null permutes
   **mouse labels once per draw**, applied across all networks and metrics.
6. **Conditioned nulls for per-mouse statistics.** Expected rank gap depends on
   where M1 places a mouse — an extreme mouse has more room to be wrong — so
   per-mouse nulls are built at that mouse's own M1 rank.
7. **Circular-shift nulls for time courses** (`rotation_timecourse.py`). Two
   smooth curves on the same 50-step window correlate trivially; significance is
   judged against all non-zero circular shifts, which preserve smoothness and
   destroy only the alignment.
8. **Cross-validated split-half** (`shared_rotation_figure.py`). Fitting the
   plane on the full average and testing both halves in it inflates reliability
   (M1 0.89–0.98); fitting on one half and testing the held-out half gives
   0.74–0.95.

---

## 4. The one positive result

`rotation_timecourse.py` → `shared_rotation_figure.py`.

Per mouse and system, average the reaches (each z-scored per unit first), take
the top-2 PC plane of that average, and measure the **net unwrapped angle** of
the averaged trajectory about the plane's origin, in cycles.

| system | median net turns per reach |
|---|---|
| M1 | 0.64 |
| kinematics | 0.78 |
| RNN | 0.84 |
| GRU+linear | 0.82 |
| vanilla RNN | 0.81 |
| MLP | 0.68 |

M1 per mouse: 0.59–0.76 in six of eight (M159 0.66; M164 0.28 on 7 reaches).
Cross-validated split-half reliability of M1's averaged trajectory: **0.74–0.95**
(median 0.90); networks 0.97–1.00. M159 and M164 cannot be split (3 and 7
reaches).

**Claim this supports:** M1 and the artificial networks both trace a reliable
rotational population trajectory of *comparable extent*, and M1's is reproducible
from independent halves of its own reaches.

**Claims it does not support:** that M1 and the networks *correspond* — every
covariation test above is null; and that ~0.7 turns is more rotation than a
smooth trajectory gives by default. The kinematics themselves sit at 0.78 turns,
so the shared extent includes the movement.

---

## 5. Open items

- **Phase-randomised surrogates** for the 0.7-turn result. Until they show ~0.7
  exceeds what a smooth 50-step trajectory gives, the caption is "comparable
  extent of rotation", not "shared rotational structure".
- **Single-reach direction consistency is plane-dependent** and was briefly
  over-claimed. Fraction of reaches turning the dominant way, concatenated-reach
  plane vs averaged-trajectory plane: M59 0.56 → 0.88, M97 0.83 → 0.67,
  M164 0.71 → 0.43, **M271 0.56 → 0.56**. Only M271, the best-powered mouse,
  shows it in both. Recording quality does not explain it (consistency vs unit
  count ρ=+0.18, vs median firing rate ρ=+0.30, vs dead-unit fraction ρ=+0.13,
  all p > 0.45).
- **n is the binding constraint, and it is fixable.** 16 mice have both neural
  and reach data; only 8 have OpenSim kinematics, so the other 8 (402 reaches)
  have no model side. At n=8 a rank correlation needs ρ ≥ 0.74 for p < 0.05; at
  n=16, ρ ≈ 0.50 suffices. See `DATA_COVERAGE` notes.
- **M1's own per-mouse ranks are uncertain to ±2–3 ranks** on a 1–8 scale, so
  six of eight mice have M1 positions the data does not determine. No ordering
  comparison can exceed that ceiling.

---

## 6. File inventory

**Estimators and per-mouse values**
`reach_all_metrics.py` · `permouse_from_reaches.py` (+`--raw`) ·
`granularity_full.py`

**Comparisons**
`arch_link_reach_corr.py` · `m1_permouse_grain.py` · `reach_seeds_link.py` ·
`level_story.py` · `level_story_reaches.py` · `topk_overlap.py` ·
`mouse_consistency.py` · `kin_tangling_link.py`

**Controls**
`seed_robustness.py` · `m1_rotation_controls.py`

**Time course and trajectories**
`rotation_timecourse.py` · `rotation_timecourse_figures.py` ·
`rotation_trajectory_figures.py` · `shared_rotation_figure.py`

**Figures**
`rank_profile*`, `report_seeds_reaches*`, `top3_*`, `mouse_consistency_*`,
`rotation_timecourse_*`, `rotation_trajectories_*`, `shared_rotation.*`
— all in `figures_mouse_ephys/`.
