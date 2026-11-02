# M1 ↔ Model Alignment Investigation — 2026-06-21

Investigation into whether real mouse M1 activity correlates with the RNN/MLP
networks trained on the kinematics→muscle mapping. Started as a correlation
check, surfaced a **data-alignment defect** in the M1 rasters that confounds
every existing M1 comparison.

All scripts run in the **`myosuite`** conda env:
`conda run -n myosuite python <script>` (with `PYTHONIOENCODING=utf-8`).

---

## TL;DR

1. **The training is mechanically correct.** RNN/MLP learn the kinematics→muscle
   map; their hidden states encode kinematics far above chance (SVCCA z≈25).
2. **The model is a kinematics proxy.** OpenSim static-optimization muscle targets
   are a near-instantaneous function of kinematics ⇒ the hidden state ≈ a
   re-encoding of kinematics ⇒ `model↔M1` reduces to `kinematics↔M1`.
3. **There is a real alignment bug in the M1 rasters.** `jpca_mouse_ephys/
   mouse_*_neural.mat` is a fixed ±1 s (2.0 s), 40 ms-binned window centred on
   **reachMax**, while the reach is only ~0.26 s anchored at **reach onset** and
   the OpenSim `.sto` kinematics sit on a synthetic 0.527 s grid. Resampling all
   to T=50 paired temporally mismatched samples → every M1 comparison ran on
   scrambled data.
4. **Fixing alignment partially overturns the prior nulls — but not for rotation.**
   Reach-windowed M1 (rebuilt from raw spikes, 150 fps key) recovers significant
   M1↔kinematics *decoding* (0/8 → 5/15 mice) and removes the old *negative*
   model↔M1 rotation correlations. A per-mouse MLP↔M1 complex-eig correlation
   appeared (ρ=0.86, n=8) but **collapses at 8-reach chunks (r=0.08, n=48)** — an
   n=8 artifact (§4c). At real power the model↔M1 *rotation* correlation is null.
5. **A ceiling the fix cannot touch:** the dataset has a single reach direction,
   so reach-specific kinematic variance is small; circulation (the most
   trustworthy rotation metric) stays null even after the fix. Net: the
   "M1 independent of models/kinematics" conclusions are **not interpretable as
   biology** as-is, but the corrected picture is *suggestive, not a clean
   positive*.

---

## 1. Starting question

> Is there any correlation between real mice's neural (M1) activations and a
> trained RNN on the kinematics→muscle mapping?

The repo already had two complementary approaches (no code change, just re-run):

| Script | What it measures |
|---|---|
| `arch_cca.py` | SVCCA representational similarity RNN/MLP/M1, per mouse, vs condition-shuffle null |
| `arch_m1_corr.py` / `arch_rotation_corr.py` | 5 rotation-metric correlations across mice |

---

## 2. Initial results — everything M1 came out null

### 2a. SVCCA: RNN/MLP ↔ M1 (`arch_cca.py`)

| Pair | mean observed | mean null | obs−null | mean z |
|---|---|---|---|---|
| RNN ↔ M1 | 0.463 | 0.459 | **+0.003** | 0.23 |
| MLP ↔ M1 | 0.421 | 0.420 | **+0.002** | 0.08 |
| RNN ↔ MLP | 0.736 | 0.326 | +0.410 | 37.3 |

RNN/MLP↔M1 sit exactly on the null. The positive control (RNN↔MLP) fires, so the
pipeline can detect shared representation — the M1 nulls are real, not broken code.

### 2b. SVCCA: each signal ↔ reach kinematics (`arch_cca_kin.py`)

| Pair (mean over 8 mice) | obs−null | mean z | sig mice |
|---|---|---|---|
| RNN hidden ↔ kinematics | +0.379 | 24.6 | 8/8 |
| MLP hidden ↔ kinematics | +0.441 | 26.9 | 8/8 |
| **M1 ↔ kinematics** | **+0.005** | **0.15** | **0/8** |

→ The models *are* kinematics encoders (positive control passes). `model↔M1`
(+0.003) ≈ `kinematics↔M1` (+0.005): the model adds no representational content
beyond kinematics. So the whole comparison reduces to "does M1 encode kinematics."

### 2c. Linear decode of kinematics from M1 (`decode_kinematics.py`)

5-fold CV by reach, PCA-10 on M1, RidgeCV, reach-shuffle null:

| Mouse | reaches | R² | null | p |
|---|---|---|---|---|
| M49 | 17 | 0.112 | 0.096 | 0.075 |
| M56 | 22 | 0.143 | 0.144 | 0.547 |
| M58 | 8 | −0.191 | −0.174 | 0.562 |
| M59 | 14 | 0.089 | 0.069 | 0.199 |
| M97 | 15 | 0.018 | −0.002 | 0.105 |
| M159 | 21 | 0.109 | 0.112 | 0.612 |
| M164 | 8 | 0.028 | 0.015 | 0.110 |
| M271 | 33 | 0.153 | 0.166 | 0.826 |
| **mean** | | **0.058** | | **0/8 sig** |

R² sits on/below the shuffle null for every mouse. A flat 0/8 contradicts decades
of motor-cortex decoding literature → points to a data problem, not biology.

---

## 3. Root-cause diagnosis

### 3a. The M1 `.mat` window vs the reach

Inspecting `mouse_*_neural.mat`:

- Condition count == df_reaches `success` count exactly (M271 33/33, M159 21/21,
  M49 21/21) → **pairing order is fine; the issue is timing.**
- Each condition `A` is **(50, n_neurons)** with `times` spanning **[−1.0, +1.0] s**
  (dt ≈ 0.041 s) centred on **reachMax** → a **2.0 s, 40 ms-binned** window.

| | real-time span | sample-0 anchor | sample-49 anchor |
|---|---|---|---|
| M1 `.mat` | **2.0 s** | reachMax − 1.0 s | reachMax + 1.0 s |
| OpenSim `.sto` kin | **0.527 s** | reach onset | reach end |

Two stacked defects:
- **Span mismatch:** reach (~0.26 s real, 0.527 s synthetic) = only ~26% of the
  2.0 s M1 window. Most M1 samples are pre/post-reach baseline with no kinematic
  counterpart.
- **Anchor mismatch:** M1 centred on reachMax; kinematics anchored at reach onset.
  The reach is asymmetric about the peak (e.g. gid sample: init→max→end =
  frames 10673→10681→10702, i.e. 8 before, 21 after), so no symmetric crop fixes it.

A window-crop sweep on the existing `.mat` was **confounded** (cropping the
already-coarse 50-sample/2 s file leaves <15 samples in the reach → upsampling +
PCA/Ridge blow-ups; e.g. mean R² −1.98 at [−0.3,0.3], numerical garbage at tighter
crops; [−0.1,0.1] hit the `mask.sum()<5` fallback = identical to full window).
The damage is baked in at raster-build time → must rebuild from raw spikes.

### 3b. Frame → ephys conversion is exact

Linear fit of `reachMax_ephys` (s) on `reachMax` (video frame) per mouse:

- **150.00 fps**, R² = 1.0000 for all 21 mice, residuals 0.01–0.06 ms
  (M156 is the lone bad mouse: one ~7 s residual reach — drop it).
- True reach duration via `(reachEnd − reachInit)/150`: median **260 ms**
  (p10 127 ms, p90 613 ms) — note this is ~2× shorter than the synthetic 0.527 s
  `.sto` grid, so the `.sto` time base is itself unreliable.
- `df_neural.json` spike trains span [8.7, 3920] s and cover every reach time.

→ A correct rebuild is feasible: window each neuron's raw spikes to the reach's
true `[reachInit, reachEnd]` interval in ephys seconds.

### 3c. The SimulationResults auxiliary files

For each reach `{gid}` in `SimulationResults/kinematics_*/`:
- `kinematics_{gid}.csv` — **real** marker trajectory (paw/wrist/shoulder/elbow,
  12-dim) on a clean clock, with header + `time` column.
- `start_time_kinematics_{gid}.csv` / `end_time_kinematics_{gid}.csv` — the reach
  onset/end **within that clip** (e.g. 0.2267 s / 0.56 s).
- `muscle_solution_{gid}.sto` — synthetic 0→0.527 s grid (89 samples, dt 0.006);
  its mapping back to the real reach is ambiguous → **do not** use for alignment.

This gives a clean co-registration: window M1 to `[reachInit, reachEnd]` (ephys)
and trim `kinematics_{gid}.csv` to `[start_time, end_time]` — both on the real reach.

---

## 4. Rebuilt analyses

### 4a. Decode from reach-windowed M1 (`decode_kinematics_rebuilt.py`, `decode_kinematics_aligned.py`)

M1 rebuilt from `df_neural.json`: spikes binned at **10 ms**, Gaussian-smoothed
(σ=2 bins), windowed to the reach, resampled to T=50. Same CV/null as original.

| Pipeline | M1 source | Target | mean R² | sig |
|---|---|---|---|---|
| Original | ±1 s/40 ms `.mat` | OpenSim `.sto` | 0.058 | 0/8 |
| Rebuilt | reach-windowed spikes | OpenSim `.sto` | 0.045 | 1/8 |
| Rebuilt | reach-windowed spikes | **real markers** | 0.065 | 2/8 |
| Rebuilt | reach-windowed spikes | **paw trajectory** | — | **5/15** |

- **Paw decode** (df_reaches `xpos/ypos_toEnd`, guaranteed same 150 fps clock as
  spikes) is the cleanest: significant in **5/15** mice — M49 R²=0.33 (p.015),
  M97 0.27 (p.005), M159 0.28 (p.005), M203 **0.41** (p.005), M103 (p.035).
- **OpenSim `.sto` decode stays null** even with fixed M1 windowing → the `.sto`
  synthetic grid is itself misaligned (confirms 3a). Use real markers / paw, not
  `.sto`.
- **Single-direction tell:** M159 real-marker R²=0.545 but null=**0.554** — the
  high absolute decode is the stereotyped reach-*average* (the shuffle captures it);
  reach-*specific* signal (obs−null) is tiny because all reaches go one way.

**Conclusion:** the flat 0/8 was *partly* an alignment artifact (fixing it recovers
significant decoding), but decoding stays weak/inconsistent because of the
single-direction ceiling.

### 4b. Rotation metrics on reach-windowed M1 (`rotation_m1_rebuilt.py`)

Reach-windowed M1 (4a), **z-scored per neuron** to match the old `.mat`
preprocessing (`prepare_mouse_data_for_jpca.py`), fed through the *same*
`rotation_metrics.analyse_data`. Conditions = the same reaches the models see.

**M1's own metrics are window-dependent** (mean over 8 mice):

| Metric | old `.mat` M1 | new reach-win M1 | old↔new r |
|---|---|---|---|
| R²_skew | 0.127 | 0.052 | 0.20 |
| Antisymmetry | 0.809 | 0.540 | 0.36 |
| Complex-eig | 0.729 | 0.486 | 0.40 |
| Circulation | 0.103 | 0.107 | **−0.39** |
| Tangling (maxQ) | 2063 | 77873 | −0.25 |

Fitted-matrix metrics drop and per-mouse **rankings reshuffle** (correlations
0.2–0.4; circulation *anti*-correlated). Circulation magnitude is stable
(0.103→0.107) — the first (non-z-scored) run's apparent circ collapse was a
raw-Hz vs z-score artifact, not windowing.

**Model↔M1 correlations flip sign** (negative with old M1 → positive with new):

`RNN hidden vs M1` (Pearson r):

| Metric | OLD .mat M1 | NEW reach-win M1 |
|---|---|---|
| R²_skew | −0.14 | +0.32 |
| Antisymmetry | −0.13 | +0.18 |
| Complex-eig | −0.33 | +0.37 |
| Tangling | −0.48 | +0.79\* (outlier) |
| Circulation | −0.20 | −0.55 |

`MLP hidden vs M1` (Pearson r / Spearman ρ):

| Metric | OLD .mat M1 | NEW reach-win M1 |
|---|---|---|
| R²_skew | −0.41 | +0.41 |
| Antisymmetry | −0.16 | **+0.64** (p.089) |
| Complex-eig | +0.20 | **+0.86 (p.006), ρ=0.83 (p.010)** ✅ |
| Tangling | −0.27 | +0.94\* (outlier) |
| Circulation | −0.47 | +0.23 |

- **Robust new hit:** MLP↔M1 complex-eigenvalue rotationality, significant on
  *both* Pearson and Spearman (old M1 gave 0.20 ns). Antisymmetry trends.
- **Ignore tangling** (0.79 / 0.94): the new `TIMES` dt (0.012 s vs old 0.04 s)
  inflates derivatives and M271's value (≈4.6e5) dominates Pearson — Spearman ns.
- **Circulation** (most model-free / eye-matching metric) stays null.

Figures: `metric_corr_rnn_m1_rebuilt.png`, `metric_corr_mlp_m1_rebuilt.png`
(2 rows: old `.mat` top, reach-windowed bottom; 5 metric columns; crimson fit line
when p<0.05).

### 4c. Granularity sweep — the per-mouse hit does not survive (`rotation_m1_granularity.py`)

Recomputed the model↔M1 correlation (reach-windowed M1) with conditions defined
three ways: per-reach (geo_metrics: circ+tangling only), 8-reach chunks
(`analyse_data`, 5 metrics), and per-mouse.

Complex-eigenvalue rotationality (the per-mouse "hit"):

| Granularity | n | MLP↔M1 | RNN↔M1 |
|---|---|---|---|
| per-mouse | 8 | r=0.89, ρ=0.86 (p.007) | r=0.41 (ns) |
| **8-reach chunks** | 48 | **r=0.08 (p.61)** | r=−0.10 (ns) |

Circulation (model-free, all three levels): null everywhere —
MLP −0.04 / 0.05 / 0.02, RNN −0.33 / 0.01 / 0.08 (per-mouse / chunk / per-reach;
per-reach n=409, |r|≤0.08).

**The per-mouse MLP-eig correlation collapses to r=0.08 at n=48 chunks** → it was a
small-n (n=8) artifact, not a real reach/chunk-level relation. Tangling hits remain
outlier-driven (M271, Spearman ns). Scattered chunk flickers point opposite ways
(RNN antisym ρ=−0.35 p.014 negative; MLP R²_skew ρ=0.29 p.047 positive) = noise.

**Corrected verdict:** at real statistical power the model↔M1 ROTATION correlation
is **null even with aligned rasters**. The alignment fix legitimately (a) removed the
old *negative* correlations (artifacts) and (b) partially restored M1↔kinematics
*decoding*, but did not yield a robust rotation correlation. Consistent with the
single-direction ceiling. Figures: `granularity_{rnn,mlp}_m1_circ.png`.

---

### 4d. RGR / R²_skew / R²_full focus (`rotation_m1_rgr.py`)

RGR = R²_skew / R²_full (the original "rotation generation ratio"), with the
dynamics-fit components, on reach-windowed M1 vs models.

**Reliability — R²_full magnitude (RGR denominator):**

| Granularity | M1 R²_full (frac<0.1) | RNN | MLP |
|---|---|---|---|
| 4-reach chunks | 0.311 (2%) | 0.314 | 0.270 |
| 8-reach chunks | **0.138 (40%)** | 0.212 | 0.192 |
| per-mouse | **0.125 (50%)** | 0.258 | 0.215 |

At powered granularities M1 R²_full ≈ 0.12 with 40–50% of fits <0.1 → RGR divides
by noise (the "RGR unreliable" caveat, re-confirmed on aligned rasters). The 4-chunk
value (0.31) is inflated by overfitting few conditions. Models' R²_full is stable.

**Model↔M1 RGR correlation flips sign with granularity (= not real):**

| Granularity | RNN↔M1 (ρ, p) | MLP↔M1 (ρ, p) |
|---|---|---|
| 4-reach chunks (98) | −0.31 (0.002) | 0.07 (ns) |
| 8-reach chunks (48) | −0.44 (0.002) | 0.25 (0.08) |
| per-mouse (8) | 0.10 (ns) | 0.69 (0.058) |

RNN-RGR is significantly *negative* at chunk level but flat per-mouse; MLP-RGR is
*positive* per-mouse but flat at chunks — contradictory ⇒ no real relationship
(the RNN negative is a denominator artifact when M1 R²_full→0). R²_skew and R²_full
individually also sign-flip across granularity. **Drop RGR; its components give no
stable model↔M1 correlation either.** Figure: `rgr_m1_granularity_mlp.png`.

### 4e. Best/worst-mouse subset selection — a dead end (`rotation_m1_subsets.py`)

Can picking extreme mice reduce noise and reveal a model↔M1 RGR/R²_skew/R²_full
correlation? No:

- **Quality-best4 vs worst4** (split by n_reaches) give *opposite* signs for the
  same metric (RNN R²_skew +0.89 vs −0.69; RNN RGR −0.52 vs +0.75) → the sign is
  set by which mice you keep, not by neurons.
- **Extreme best2/worst2** (n=4, ranked on the M1 metric itself = circular) flips
  with one mouse (RNN R²_skew +0.56; drop M58 → +0.93, drop M271 → −0.21).
- **The only LOO-stable correlations are sample-size confounds.** Confound table:

  | signal | quantity | r vs n_reaches | r vs n_neurons |
  |---|---|---|---|
  | M1 | R²_full | **+0.80** | −0.38 |
  | RNN | R²_full | −0.43 | −0.23 |
  | M1 | RGR | −0.29 | **+0.63** |

  RNN↔M1 R²_full = −0.69 is M1 (+0.80 vs n_reaches) vs RNN (−0.43 vs n_reaches)
  sharing the data-quantity axis; MLP↔M1 RGR = +0.67 rides the n_neurons confound
  (and RGR is the unreliable ratio, dead at chunk level, §4d).

**M1 R²_full correlates +0.80 with the number of reaches recorded** — per-mouse M1
rotation metrics are largely a function of data quantity, not cortical dynamics.
No robust model↔M1 rotation correlation exists to recover by subsetting.

## 5. Interpretation — two compounding confounds

1. **Temporal misalignment** (±1 s/40 ms rasters + synthetic `.sto`) — *real, now
   fixable.* Confirmed: fixing it recovers decoding and flips correlation signs.
2. **Single reach direction** — *not fixable by alignment.* Limits reach-specific
   kinematic variance; likely the dominant ceiling on every M1 result.

Therefore the prior conclusions (`m1-model-rgr-no-correlation`,
`m1-kinematics-rotation-no-correlation`) ran on scrambled M1 and the *negative*
correlations they reported were artifacts. But the corrected analysis does **not**
flip them to positive either: the granularity sweep (§4c) shows the model↔M1
rotation correlation is null at real statistical power (the per-mouse MLP-eig hit
was an n=8 artifact). Net: the M1 *rotation* comparison is null, now for a
defensible reason rather than an alignment-confounded one. The one genuine gain
from the fix is on the *decoding* side — M1 does carry reach kinematics (§4a).

---

## 6. What was created / changed

### New scripts (`scripts/mouse_data/`)
- `decode_kinematics_rebuilt.py` — reach-windowed M1 vs OpenSim `.sto` (A) and paw
  trajectory (B).
- `decode_kinematics_aligned.py` — reach-windowed M1 vs real `kinematics_{gid}.csv`
  markers trimmed to `start_time/end_time` (cleanest co-registration).
- `rotation_m1_rebuilt.py` — 5 rotation metrics + RNN/MLP↔M1 correlations on
  reach-windowed (z-scored) M1, OLD vs NEW, with scatter figures.
- `rotation_m1_granularity.py` — model↔M1 rotation correlation at per-reach /
  8-reach-chunk / per-mouse granularity (the test that exposed the n=8 artifact).
- `rotation_m1_rgr.py` — RGR / R²_skew / R²_full focus: magnitudes + model↔M1
  correlations across granularities (RGR confirmed unusable; correlations sign-flip).
- `rotation_m1_subsets.py` — best/worst-mouse subset selection + leave-one-out +
  sample-size confound check (shows subsetting is a dead end; M1 metrics track n_reaches/n_neurons).
- `ALIGNMENT_INVESTIGATION_2026-06-21.md` — this document.

### New figures (`figures_mouse_ephys/`)
- `decode_kinematics_rebuilt_opensim.png`, `decode_kinematics_rebuilt_paw.png`
- `decode_kinematics_aligned.png`
- `metric_corr_rnn_m1_rebuilt.png`, `metric_corr_mlp_m1_rebuilt.png`
- (also refreshed `cca_rnn_mlp_m1_null.png`, `cca_vs_kinematics_null.png`,
  `decode_kinematics.png` by re-running existing scripts)

### Existing scripts — re-run only, **not modified**
`arch_cca.py`, `arch_cca_kin.py`, `decode_kinematics.py`,
`rotation_metrics.py` / `arch_rotation_corr.py` (imported as-is). The original
analysis code was left intact; all rebuilds are additive parallel scripts.

### Implementation notes / pitfalls fixed along the way
- **z-scoring**: reach-windowed rasters must be per-neuron z-scored to match the
  old `.mat` preprocessing; raw Hz explode tangling.
- **`.sto` is not usable for alignment** (synthetic grid) — use `kinematics_{gid}.csv`
  + `start/end_time` or the paw trajectory.
- **Tangling dt-sensitivity**: `TIMES` dt differs from the old `.mat`, so tangling
  values/correlations are not comparable across pipelines — drop or fix dt.

### Memory updates (`~/.claude/.../memory/`)
- **Created** `m1-raster-alignment-artifact.md` (full diagnosis + results above).
- **Caveated** `m1-model-rgr-no-correlation.md` and
  `m1-kinematics-rotation-no-correlation.md` — their M1 nulls flagged as
  alignment-confounded, pending re-run.
- **Updated** `MEMORY.md` index.

---

## 7. Recommended next steps

1. **Permutation/condition-shuffle null** for `rotation_m1_rebuilt.py` (mirror
   `arch_cca.py`) — test the MLP-eig hit and sign-flips properly, not raw Pearson
   on 8 points.
2. **Drop or dt-fix tangling**; focus eig + antisymmetry + circulation.
3. **Co-register the OpenSim kinematics** to the real reach clock (via
   `start/end_time`) if the `.sto`-based model input is to be reused, and consider
   retraining if timestamps shift the input.
4. **Address the single-direction ceiling**: if the broader Welle dataset has any
   directional/target variation, incorporate it; otherwise frame results as
   "rotation extent matches, reach-specific correspondence not testable here."

---

## 8. Reproduce

```bash
cd scripts/mouse_data
export PYTHONIOENCODING=utf-8            # ρ in summaries crashes cp1252 stdout
conda run -n myosuite python arch_cca.py
conda run -n myosuite python arch_cca_kin.py
conda run -n myosuite python decode_kinematics.py
conda run -n myosuite python decode_kinematics_rebuilt.py
conda run -n myosuite python decode_kinematics_aligned.py
conda run -n myosuite python rotation_m1_rebuilt.py
```
