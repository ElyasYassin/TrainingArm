#!/bin/bash
# Rerun the delay-50 analysis chain on the strict-split networks.
# Waits for run_delay_sweep.sh (another session), which trains fb150only + fb100only LSTM
# and rebuilds tangling_seed_report / metrics_vs_untrained -- those are not repeated here.
# Direct env python: concurrent `conda run` calls crash.
set -u
cd "$(dirname "$0")"
PY=/c/Users/Elyas/Anaconda3/envs/myosuite/python.exe
until grep -q "DELAY SWEEP DONE" run_delay_sweep.log 2>/dev/null; do sleep 120; done
echo "=== $(date +%T) delay sweep finished"
for s in tangling_compare lstm_compare delay50_corr_scatter delay50_tangling_robust \
         delay50_level_shape delay50_extremes within_mouse_split delay50_cca delay50_tangling \
         training_toward_m1 similarity_to_m1; do
  echo "=== $(date +%T) $s"
  $PY $s.py > $s.log 2>&1; echo "    exit $?"
done
echo "=== $(date +%T) ALL DONE"
