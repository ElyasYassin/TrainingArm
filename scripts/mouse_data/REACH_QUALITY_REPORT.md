# Reach-quality re-analysis — 2026-07-29 (updated 2026-08-16)

Re-run of `metric_correlation_report.py` restricted to the manually screened good
reaches in `reachQuality.xlsx`, compared like-for-like against the same analysis
on all reaches.

**Headline: every significant M1↔model rotation correlation in the previous report
disappears when the analysis is restricted to good reaches (8 of 50 significant →
0 of 50). The RNN↔MLP correlations survive and strengthen (11 of 25 → 13 of 25),
despite the sample more than halving.**

---

## 0. Update 2026-08-16 — v2 filter (Mazen's M271 re-review)

**The result holds. M1↔model stays at 0 of 50; RNN↔MLP goes 13 → 15 of 25.**

A second-pass review of the M271 block arrived as a third column
(`MAZEN REVIEW`) in a re-export of the screen. Column 2 of that export is
byte-identical to `reachQuality.xlsx` — same 409 gids, same 185/224 split, zero
disagreements — so the *only* new information is Mazen's review, and it touches
only M271 (gids 2702–2818).

Mazen re-reviewed 52 of M271's 53 rejected reaches but only 8 of its 62 accepted
ones, so a blank means "not re-reviewed", not "agrees". **Merge rule: Mazen's
call overrides where labeled, blank keeps the original screen.**

| | v1 | v2 |
|---|---|---|
| Reaches kept | 185 / 409 (45%) | **213 / 409 (52%)** |
| M271 kept | 62 / 115 | **90 / 115** (29 rescued, `2706` dropped) |
| Other 7 mice | — | unchanged |
| M1↔model significant | 0 / 50 | **0 / 50** |
| RNN↔MLP significant | 13 / 25 | **15 / 25** |

The rescued reaches do pull the M1 tangling correlations back toward the
unfiltered values without reaching significance — `all8 Tangling MLP-M1` goes
r=−0.13 (v1 keep) → **+0.28, p=0.502** (v2 keep) against r=+0.95, p=0.000
unfiltered; `extremes Tangling MLP-M1` goes −0.02 → **+0.88, p=0.119** against
+0.99 unfiltered. Consistent with poor-quality M271 reaches carrying the
original effect, but this is the weakest part of the evidence and n=4 on
`extremes`.

`qc_robustness.py` re-run on the 6 full-pool mice: still **0** significant
M1↔model. M271 keeps a full best-8 pool in both versions, and M159 (3) / M164
(7) are unaffected by the M271 re-review, so section 5 is unchanged.

**Reproducibility caveat found during this re-run — and it is M1-only.** Comparing
the two runs on the `all` variant, which the filter does not touch, so any delta
is pure run-to-run noise:

| system | per-mouse values differing between runs |
|---|---|
| `m1_new` | 15 / 40 |
| `rnn` | **0 / 40** |
| `mlp` | **0 / 40** |

The RNN and MLP paths are exactly reproducible; only the M1 path is stochastic.
So RNN/MLP deltas between filter versions are real effects, while M1 deltas need
a noise floor. At the correlation level the drift showed up as 33 of 75 `all`
rows moving (median |Δr|=0.000, max 0.291) and the `all` M1↔model significant
count wandering 8 → 7 by itself — so treat individual row flips near p=0.05 as
noise. The 0/50 vs 8/50 contrast is far outside that drift, and is what the
conclusion rests on.

Note also that `qc_permouse.pkl` / `qc_chunks_K*.pkl` are loaded unconditionally
— **delete them before any re-run** or the script silently replays the old
numbers under the new filter.

**What actually changed for M271.** Deterministic (real) moves: MLP circulation
0.039 → 0.221, MLP tangling 3.9e4 → 1.1e5, MLP eigscore 0.531 → 0.437, RNN
circulation 0.121 → 0.043, RNN antisymmetry 0.746 → 0.669 — but RNN eigscore is
flat (0.680 → 0.677). M1 against its own noise floor: antisymmetry 0.079 → 0.036
(±0.008, real), tangling 2.2e5 → 3.8e5 (±8.8e4, marginal), eigscore 0.088 →
0.062 (±0.017, marginal), circulation 0.045 → 0.051 (±0.079, noise). M271's M1
eigscore stays the extreme low outlier of the eight mice either way.

Two structural effects worth carrying forward:

- **M271's jPCA fit improved** — M1 `r2_full` 0.179 → **0.301**, MLP 0.142 →
  0.205, crossing out of the ~0.1–0.26 band where the rotation metrics are
  unreliable.
- **M271 now dominates the chunk schemes**: 6/15 → **9/18** points at K=10 and
  12/33 → **18/39** at K=5. The chunk schemes are the better-powered test, and
  roughly half their points now come from the one mouse that has historically
  carried every significant M1↔model correlation. The 0/50 null is unaffected,
  but any future *positive* chunk-scheme result must be re-checked with M271
  held out.

Sections 1–7 below describe the v1 analysis as originally written; per-mouse
counts and correlation tables there are the v1 numbers unless stated otherwise.
The v1 outputs are archived in `qc_v1_archive/`.

---

## 1. The Excel file

`reachQuality.xlsx`, one sheet (`in`), two columns.

| Column | Meaning |
|---|---|
| `index` | Global reach id — same id as `df_reaches.json["index"]` and the `{gid}` in `SimulationResults/*/muscle_solution_{gid}.sto` (`DATA_README.md:132`) |
| `useData` | `1` = good reach, keep; `0` = drop |

Verified rather than assumed:

1. **524 data rows, 409 unique indices.** The sheet was assembled from two
   overlapping passes (the index sequence restarts at rows 60, 65, 238, 353).
   All 115 duplicated indices **agree** on `useData` — zero conflicts — so
   collapsing them is lossless. `reach_quality.py` raises if that ever changes.
2. **Exact coverage.** All 409 indices exist in `df_reaches.json`, and they are
   precisely the 409 reaches of the 8 mice in `traj_by_mouse.pkl`. No extras,
   no gaps — which is what makes the mapping conclusive rather than plausible.
3. **`useData` is independent information**, not a restatement of the outcome
   label. Keep-rate is near-flat across `behaviors`: success 49%, grasp_fail 48%,
   reach_fail 36%, retrieval_fail 53%. It screens reach/tracking quality, not
   task success.

## 2. What the filter costs

185 of 409 reaches survive (45%), very unevenly:

| Mouse | all | keep | %keep | best-8 pool after filter | chunks @K=10 |
|---|---|---|---|---|---|
| 49 | 23 | 14 | 61% | full (8) | 1 |
| 56 | 40 | 28 | 70% | full (8) | 2 |
| 58 | 26 | 22 | 85% | full (8) | 2 |
| 59 | 33 | 25 | 76% | full (8) | 2 |
| 97 | 115 | 24 | 21% | full (8) | 2 |
| 159 | 43 | **3** | **7%** | **only 3** | 0 |
| 164 | 14 | 7 | 50% | **only 7** | 0 |
| 271 | 115 | 62 | 54% | full (8) | 6 |
| **Total** | **409** | **185** | **45%** | | **15** (was 38) |

All 8 mice clear `MIN_REACHES=3`, so the per-mouse schemes keep n=8 — but M159
lands exactly on the threshold. The chunk scheme loses 60% of its points and two
mice contribute nothing, so a K=5 variant was added to recover power (33 points).

## 3. Method

Both variants are recomputed from `traj_by_mouse.pkl` through the **same code
path**, so the old→new delta is attributable to the filter alone. Diffing
against the cached `resemblance_rows_full.pkl` would have confounded the filter
with a different entry point (`resemblance_levels.py`).

Sanity check against those cached values: RNN and MLP eigscores reproduce to
three decimals for all 8 mice. `m1_new` reproduces exactly for 4 mice and
differs slightly for M49 (0.747 vs 0.735), M56 (0.581 vs 0.608), M164 (0.507 vs
0.482) and M271 (0.097 vs 0.077) — small, but it means the cached M1 numbers
came from a marginally different reach set. Worth resolving separately; it does
not affect the comparison here, which is internally consistent.

Note that `analyse_data` selects the **best 8** reaches by rotationality score
(`rotation_metrics.py:60`), so for most mice the filter changes *which* 8 win
rather than how many.

## 4. Result — M1↔model correlations collapse

Significant (p<0.05) M1↔model tests, across 5 schemes × 5 metrics × 2 pairs:

| | all reaches | good reaches |
|---|---|---|
| **M1↔model significant** | **8 / 50** | **0 / 50** |
| RNN↔MLP significant | 11 / 25 | 13 / 25 |

The strongest effects in the previous report were tangling-based, and they
invert outright:

| Scheme | Metric | Pair | all reaches | good reaches |
|---|---|---|---|---|
| all8 | Tangling | MLP-M1 | **r=+0.94, p=0.001** | r=−0.13, p=0.753 |
| all8 | Tangling | RNN-M1 | **r=+0.80, p=0.016** | r=−0.08, p=0.853 |
| all8 | Complex-eig | MLP-M1 | **r=+0.85, p=0.008** | r=+0.39, p=0.345 |
| extremes | Tangling | MLP-M1 | **r=+0.99, p=0.009** | r=−0.02, p=0.975 |
| extremes | Tangling | RNN-M1 | **r=+0.96, p=0.042** | r=−0.34, p=0.662 |
| extremes | Antisymmetry | MLP-M1 | **r=+0.98, p=0.017** | r=+0.84, p=0.163 |
| chunks10 | R2_skew | MLP-M1 | **r=+0.52, p=0.001** | r=+0.35, p=0.203 |

Meanwhile RNN↔MLP agreement *improves* — the expected direction, since both
models read the same kinematics and cleaning the input should make them agree
more. This is the positive control that says the filter is removing noise rather
than just destroying power:

| Scheme | Metric | all reaches | good reaches |
|---|---|---|---|
| all8 | R2_skew | r=+0.65, p=0.079 | **r=+0.93, p=0.001** |
| all8 | Antisymmetry | r=+0.45, p=0.259 | **r=+0.79, p=0.021** |
| all8 | Complex-eig | r=+0.71, p=0.048 | **r=+0.83, p=0.011** |
| chunks10 | R2_skew | r=+0.43, p=0.006 | **r=+0.79, p=0.000** |
| chunks5 | Tangling | r=+0.37, p=0.001 | **r=+0.66, p=0.000** |

## 5. Robustness — the condition-count confound is ruled out

M159 (3 reaches) and M164 (7) are analysed with fewer jPCA conditions than the
other six after filtering. Tangling is a max over pairwise ratios, so it scales
with point-cloud size — those two mice are not directly comparable, and they
also moved the most (M159 m1 eigscore 0.395→0.620, M164 0.482→0.784). They could
have driven the collapse on their own.

`qc_robustness.py` re-runs on the **6 mice that keep a full best-8 pool**, so
condition count is identical (8) in both variants and the only difference is
*which* reaches:

| Metric | Pair | all reaches (n=6) | good reaches (n=6) |
|---|---|---|---|
| Tangling | MLP-M1 | **r=+0.94, p=0.005** | r=−0.32, p=0.535 |
| Tangling | RNN-M1 | r=+0.80, p=0.057 | r=−0.23, p=0.665 |
| Complex-eig | MLP-M1 | **r=+0.86, p=0.027** | r=+0.48, p=0.337 |
| R2_skew | RNN-MLP | **r=+0.96, p=0.003** | **r=+0.93, p=0.008** |

Significant M1↔model correlations on those 6 matched mice: **0**. The collapse
is not a condition-count artifact and is not driven by the two depleted mice.

## 6. Interpretation and caveats

The previously significant M1↔model correlations were carried by poor-quality
reaches. This strengthens the existing null result rather than overturning it:
M1 rotation is independent of model rotation, and the handful of positive
correlations that survived earlier screens were artifacts.

Caveats, in order of how much they should worry you:

- **n=8 mice.** Even the "significant" old results were fragile at this size;
  the per-mouse schemes cannot carry much weight either way. The chunk schemes
  are the better-powered test and agree.
- **M159 keeps 3 reaches** — its per-mouse values are near-meaningless and it
  should probably be dropped from any published version. Section 5 shows the
  conclusion holds without it.
- **This is not an independent replication.** The QC filter and the metrics are
  applied to the same 409 reaches; nothing new was collected.
- **M1 alignment.** The known raster-alignment artifact (±1 s / 40 ms windows
  centred on reachMax vs the ~0.26 s reach) is *not* addressed here. These
  M1 numbers inherit it. Re-running on reach-windowed rasters remains open, and
  should happen before this result is treated as settled.

## 7. Files

| File | What |
|---|---|
| `reach_quality.py` | Loader; `load_quality()` returns v2 by default, `load_quality("v1")` for the original |
| `reachQuality_v2_raw.csv` | Raw two-reviewer export (useData + `MAZEN REVIEW`) |
| `reachQuality_v2.csv` | Merged canonical screen, with `useData_v1` / `mazen_review` provenance columns |
| `build_reach_quality_v2.py` | Builds the merged csv from the raw export; prints the diff |
| `qc_v1_archive/` | v1 outputs (json, figures, metric caches) kept for comparison |
| `metric_correlation_report_qc.py` | Both variants, 5 schemes, figures + JSON |
| `qc_robustness.py` | Matched-condition-count check (section 5) |
| `figures_mouse_ephys/report_qc_<scheme>.png/.svg` | Correlation grids, good reaches |
| `figures_mouse_ephys/report_qc_delta.png/.svg` | Every correlation, all vs good |
| `report_summary_qc.json` | 150 correlation rows + per-mouse values |
| `report_summary_qc_robustness.json` | Section 5 numbers |
| `qc_permouse.pkl`, `qc_chunks_K{10,5}.pkl` | Metric caches (delete to recompute) |
