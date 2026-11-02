# M1 alignment fix — re-analysis — 2026-08-02

Follow-up to `REACH_QUALITY_REPORT.md`, which closed on the open caveat that the
M1↔model rotation results still inherited a raster-alignment defect. This report
locates the defect (it was **not** where that caveat said), fixes it, and re-runs
the same 5 schemes × 5 metrics × 3 pairs on both reach sets.

**Headline: the clean good-reach null does not survive the fix (0/50 → 4/50
significant M1↔model), and the old all-reaches headline does not survive either
— the tangling correlations that carried it (r=+0.94, p=0.001) collapse to
r=+0.17, p=0.680. Both the previously significant and the previously null results
were contaminated, in opposite directions. Once corrected, M1↔model is still
null on any honest reading (4/50 ≈ chance), with one exception worth chasing:
R²_skew MLP↔M1, the only cell that holds its sign and grows with sample size
across every granularity.**

![alignment summary](figures_mouse_ephys/report_alignment_summary.png)

---

## 1. The caveat in the previous report was wrong

`REACH_QUALITY_REPORT.md:149-152` states that the ±1 s / 40 ms reachMax-centred
`.mat` rasters were still in play. They were not. `traj_by_mouse.pkl` — which
every number in that report is computed from — builds M1 through
`rotation_m1_rebuilt.m1_reach()`: raw spikes from `df_neural.json`, 10 ms bins,
Gaussian σ=2 bins, windowed to the true reach `[reachInit, reachEnd]` via the
exact 150 fps key (`metric_correlation_report.py:66-74`). That half of
[[m1-raster-alignment-artifact]] was already fixed when the cache was built.

The real defect was on the **model** side, and it is invisible unless you go and
measure the OpenSim files.

## 2. The actual defect — measured, not assumed

`m1_alignment_fix.check_alignment()` reads all 524 reaches and reports:

| Quantity | Value |
|---|---|
| `start_time_kinematics_{gid}` | 0.226667 s — **1 unique value across 524 files** |
| `end_time_kinematics_{gid}` | 0.560000 s — **1 unique value** |
| model window (`end − start`) | 0.333333 s = **exactly 50 frames** |
| `clip_duration − reach_duration` | 0.660000 s — identical for all 524 |
| true reach duration | p10 = 0.107, median = 0.253, p90 = 0.657 s |
| reaches longer than the model window | **39%** |

Because `clip_dur − reach_dur` is a hard constant, the clip always begins exactly
0.2267 s before reach onset — so `start_time` *is* the reach onset, and
`end_time` is onset + ⅓ s, **not** `reachEnd`. The `.sto` / `muscle_kinematics`
89-sample "0.527 s" grid is a synthetic re-gridding of that fixed 50-frame window.

Independently confirmed by regressing the raw markers (`kinematics_{gid}.csv`)
onto the OpenSim markers over candidate windows. At offset 0 from onset, mean R²
by window length peaks precisely at ⅓ s:

| window (s) | 0.15 | 0.20 | 0.25 | 0.30 | **0.3333** | 0.40 | 0.45 | 0.527 | 0.60 |
|---|---|---|---|---|---|---|---|---|---|
| mean R² | 0.841 | 0.858 | 0.862 | 0.870 | **0.877** | 0.840 | 0.802 | 0.768 | 0.762 |

So:

- **model** (RNN/MLP hidden states) spans `[onset, onset + ⅓ s]` — fixed
- **M1** spanned `[reachInit, reachEnd]` — variable, median 0.253 s

both resampled to T=50 and compared as jPCA conditions. The two populations were
mapped onto each other across physical spans differing by ~0.3× to ~2×, per reach.

## 3. The fix

Window M1 to `[onset, onset + ⅓ s]` — the identical physical interval the model
input covers — in ephys seconds via the 150 fps key. Nothing else changes: same
spikes, bins, smoothing, z-scoring, resampling, `rotation_metrics.analyse_data`,
reach sets, and schemes. **The RNN/MLP hidden states are reused verbatim from
`traj_by_mouse.pkl`**, so the delta is attributable to the M1 window alone.

The control works: **20 of the 25 RNN↔MLP rows are numerically identical before
and after**, to every printed digit. The 5 exceptions are all in the `extremes`
scheme, which by construction selects the 2 lowest + 2 highest **M1** mice for
each metric (`metric_correlation_report_qc.py:181-185`) — the M1 values moved, so
the mouse subset moved. Read the `extremes` row of any table below as a different
set of mice, not a different model.

## 4. Result

| M1 window | reach set | M1↔model sig. | RNN↔MLP sig. |
|---|---|---|---|
| true reach `[reachInit, reachEnd]` | all (409) | 8 / 50 | 11 / 25 |
| true reach | good (185) | **0 / 50** | 13 / 25 |
| model window `[onset, onset+⅓s]` | all | 4 / 50 | 11 / 25 |
| model window | good | **4 / 50** | 13 / 25 |

### 4a. The good-reach null weakens

Four M1↔model correlations reappear once the windows match (panel B, right):

| Scheme | Metric | Pair | true-reach window | model window |
|---|---|---|---|---|
| all8 | Circulation | RNN-M1 | r=+0.28, p=0.503 | **r=+0.78, p=0.024** |
| no_outlier | Circulation | RNN-M1 | r=+0.25, p=0.595 | **r=+0.79, p=0.036** |
| chunks5 | Complex-eig | MLP-M1 | r=+0.07, p=0.701 | **r=+0.39, p=0.025** |
| chunks5 | R2_skew | MLP-M1 | r=+0.28, p=0.117 | **r=+0.53, p=0.001** |

### 4b. The old all-reaches headline was a window artifact

The tangling effects that dominated the original report evaporate:

| Scheme | Metric | Pair | true-reach | model window |
|---|---|---|---|---|
| all8 | Tangling | MLP-M1 | **r=+0.94, p=0.001** | r=+0.17, p=0.680 |
| all8 | Tangling | RNN-M1 | **r=+0.80, p=0.016** | r=+0.18, p=0.671 |
| extremes | Tangling | MLP-M1 | **r=+0.99, p=0.009** | r=+0.79, p=0.209 |
| extremes | Tangling | RNN-M1 | **r=+0.96, p=0.042** | r=+0.59, p=0.407 |

The mechanism is visible in M1's own metrics — mean tangling drops **10×**,
76,940 → 7,265 (all reaches; 44,225 → 5,481 on good reaches), with every mouse
far below the diagonal:

![M1 metric shift](figures_mouse_ephys/report_alignment_m1_shift.png)

Tangling is a velocity-over-distance ratio. Under the variable-length window each
reach was resampled to T=50 from anywhere between ~6 and ~120 bins, so the
derivative scale tracked reach duration. **Tangling was substantially measuring
how long the reach was.** The other four metrics shift modestly upward and stay
rank-correlated with their old values (all reaches: Complex-eig 0.505→0.702,
r=+0.82; Antisymmetry 0.573→0.774, r=+0.78; R²_skew 0.063→0.145, r=+0.90;
Circulation 0.100→0.113, r=−0.20).

The fix also removes a systematic sign bias: **34 of 150 tests change sign, 28 of
them negative→positive** (14 flips on all reaches, 20 on good reaches),
concentrated in Circulation and Tangling. This reproduces the direction reported
in [[m1-raster-alignment-artifact]] — misalignment was manufacturing negative
M1↔model correlations.

![before/after every correlation](figures_mouse_ephys/report_aligned_delta.png)

## 5. Do the four survivors mean anything?

Mostly no. 4/50 at α=0.05 is the 2.5 you expect by chance, and the granularity
test (panel C) separates signal from small-*n* mirage — a real effect should hold
as the number of points grows, not evaporate.

| Metric / pair | extremes (4) | no_outlier (7) | all8 (8) | chunks10 (15) | chunks5 (33) | verdict |
|---|---|---|---|---|---|---|
| Circulation RNN-M1 | +0.89 | **+0.79\*** | **+0.78\*** | +0.12 | −0.22 | per-mouse only, flips — **mirage** |
| Complex-eig RNN-M1 | +0.64 | +0.65 | +0.69 | +0.10 | +0.07 | same shape — mirage |
| Complex-eig MLP-M1 | +0.20 | +0.27 | +0.38 | +0.25 | **+0.39\*** | weak, positive throughout |
| **R2_skew MLP-M1** | −0.02 | +0.00 | +0.13 | +0.43 | **+0.53\*\*** | **holds and strengthens with n** |
| Tangling MLP-M1 | −0.45 | −0.24 | −0.28 | −0.15 | +0.04 | null |

R²_skew MLP↔M1 is the only cell that behaves like a real effect. Across
no_outlier → all8 → chunks10 → chunks5 it runs +0.00, +0.13, +0.43, **+0.53\***
on good reaches and +0.40, +0.50, **+0.44\***, +0.13 on all reaches — positive
everywhere, rising rather than collapsing as points are added, and never
sign-flipping. It is one metric out of five and one pair out of two, so it is a
lead, not a finding.

## 6. Where this leaves the conclusions

1. **`REACH_QUALITY_REPORT.md` §4 needs rewriting.** Its strongest evidence — the
   tangling collapse under the QC filter — was comparing two artifacts. Both the
   +0.94 "before" and the −0.13 "after" came from duration-contaminated tangling.
2. **Its §6 alignment caveat needs replacing**, in both directions: the `.mat`
   problem it names was already fixed; the problem it missed was real.
3. **The M1↔model null survives**, and now on better grounds — it no longer rests
   on a metric that was measuring reach duration.
4. **The RNN↔MLP result is untouched and remains the solid one:** 13/25
   significant on good reaches, R²_skew significant in all five schemes,
   Complex-eig in four. Two architectures reading the same kinematics agree on
   rotational structure; neither agrees with M1.

## 7. Caveats

- **The fix aligns to the OpenSim solve window, not the reach.** For 39% of
  reaches that window ends before the reach does; for the median reach it
  includes ~80 ms of post-reach. This is inherent — the muscle solution only
  exists there. The complementary test (trim the *model* side to
  `[onset, onset+reach_dur]`, feasible for the 61% of reaches shorter than ⅓ s)
  would put the true reach on both sides and has not been run.
- **n = 8 mice.** The per-mouse schemes (all8, no_outlier, extremes) cannot carry
  weight either way; §5 exists precisely because they disagree with the
  better-powered chunk schemes.
- **M159 keeps 3 reaches** after the QC filter and should be dropped from any
  published version.
- **Not an independent replication.** Same 409 reaches, same metrics; only the
  M1 window changed.
- **Multiple comparisons are uncorrected** throughout, here and in the previous
  report. At 50 M1↔model tests per condition, 4 hits is the null expectation.

## 8. Files

| File | What |
|---|---|
| `m1_alignment_fix.py` | The fix + full re-run; `check_alignment()` prints the §2 evidence |
| `alignment_summary_figure.py` | The two headline figures |
| `traj_by_mouse_aligned.pkl` | M1 rebuilt on the model window (RNN/MLP copied verbatim) |
| `report_summary_aligned.json` | 150 correlation rows + per-mouse values |
| `aligned_permouse.pkl`, `aligned_chunks_K{10,5}.pkl` | Metric caches (delete to recompute) |
| `figures_mouse_ephys/report_alignment_summary.png/.svg` | Panels A–C above |
| `figures_mouse_ephys/report_alignment_m1_shift.png/.svg` | M1's own metrics, before vs after |
| `figures_mouse_ephys/report_aligned_delta.png/.svg` | All 150 correlations, before vs after |
| `figures_mouse_ephys/report_aligned_<scheme>_<variant>.png/.svg` | The 10 full correlation grids |

Run: `cd scripts/mouse_data && conda run -n myosuite python m1_alignment_fix.py`
(delete the `aligned_*.pkl` caches first to force recomputation), then
`python alignment_summary_figure.py`.
