# Delay-50 results

Strict v2 retrain (2026-10-15): 20 seeds x 5 archs, trained + untrained twins (same initial weights), 6 mice, M159 excluded.
Tangling = Russo Q on the reach-averaged trajectory, median summary. M1 = 0.066.
File suffixes: `rnn` = GRU+MLP, `gru_linear` = GRU+lin, `lstm`, `pure_rnn` = vanilla RNN, `mlp`.
All files are copies. Scripts import helpers from `scripts/mouse_data/`, so run them from there.

## 1_tangling_correlations (across-mouse: net tangling vs M1 tangling)
- `delay50_seeds_tangling_<arch>`: 20 panels per arch, one per seed. Each dot is a mouse, x = net, y = M1, with Pearson r.
- `delay50_seed_strip_tangling`: every seed's r by arch, trained (filled) vs untrained (open).
- `delay50_extremes_slope`: M271 (least tangled) vs M97 (most tangled) in every system. These two mice carry the correlation.
- `delay50_tangling_robust`: the same correlation over 54 analysis variants.
- Caveat: at the default settings the partial r looks like LSTM +0.62 > GRU+MLP +0.41 > vanilla +0.25 > MLP ~0.
  Across variants it flips sign, and untrained nets correlate as well. With n=6 mice, power is about 0.5 even for a perfect model.

## 2_trajectories
- `lstm_trajectories_fb50only`: PC1-PC2 of the reach-averaged trajectory, median-tangling seed per arch vs M1 (black), each mouse.
- `delay50_extremes_traj`: M271 vs M97 for M1, the kinematics input, and every arch, untrained | trained, with Q shown.
  Training turns tangled, input-like loops into smooth, separated arcs.

## 3_trained_vs_untrained
- `metrics_vs_untrained`: all 5 rotation metrics, trained vs untrained per arch. At delay 50, tangling drops with training
  (GRU 0.13, about 2x M1), and R2_skew/antisymmetry rise "beyond input" for all 5 archs.
- `delay50_level_shape`: trained < untrained in 20/20 seeds for gated nets across 108 variants.
  The ordering gated < vanilla < MLP holds; the fold-from-M1 ranges 2-125x, so quote the ordering, not a ratio.
  Shape similarity rises with training but is generic: shuffled M1 matches it.
- `training_toward_m1`: how far training moves each arch toward M1.

## 4_vs_muscles_and_feedback (tangling vs the inputs and outputs)
- `tangling_principle`: Russo Q(t) per time point vs muscle Q(t).
  - M1 is below the muscles at 100% of time points in 6/6 mice, about 11x.
  - Spike-shuffled M1 is 5.6x below.
  - Kinematics (the delayed feedback input) is about equal to the muscles.
  - Delay-50 nets are about 3x below; cue GRUs are 13-16x below (≈ M1).
  - Bottom panels: Q(t) time course and its correlation with M1. This correlation is weak (shuffled M1 matches it), so supplement only.
  - The top-right panel covers all conditions, including delay 50.
- `delay50_tangling`: delay-50 levels with the M1 range, the kinematics line and the muscle line (left); per mouse (right).
  - Older run (4 archs). The current numbers are in `../delay50_all_metrics_table.txt`.

## 5_other_metrics (R2_skew, Complex-eig, Antisymmetry, Circulation)
- `delay50_seed_strip_<metric>`: across-mouse r with M1 per seed, trained vs untrained.
- `delay50_seeds_<metric>_<arch>`: per-seed scatters, as in folder 1.
- Levels and trained-vs-untrained results for all 6 metrics are in `3_trained_vs_untrained/metrics_vs_untrained.png`.
  - The delay-50 column is the third.
  - The figure also draws the kinematics and muscle reference lines.
- Every value is tabulated in `../delay50_all_metrics_table.txt`.
- Across-mouse correlations for these metrics are in `1_tangling_correlations/delay50_corr_scatter.log`. Only tangling is mostly positive, and it doesn't separate trained from untrained.
- Caveat: for every one of these metrics, M1 falls inside its spike-shuffle range. R2_skew is 0.71 vs a shuffle of 0.59-0.73, and Complex-eig is 0.85 vs 0.77-0.87.
  So they don't measure M1's dynamics beyond smoothing. Only tangling is clearly outside its shuffle (0.066 vs 0.11-0.15), so it remains the headline metric.

## delay50_all_metrics_table.txt
M1, spike-shuffled M1, kinematics, muscles and every arch trained/untrained, for all 6 metrics, with Holm p.
