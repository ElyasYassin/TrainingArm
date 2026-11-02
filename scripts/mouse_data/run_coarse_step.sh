#!/bin/bash
# Coarse time-step retrain (coarse_step_train.py): delay 50 + cue-only, x2 and x4, 20 seeds.
set -u
cd "$(dirname "$0")"
PY="conda run --no-capture-output -n myosuite python"
run () { echo "=== $(date +%T) $*"; $PY "$@" 2>&1 | grep -v "INCLUDE\|OCL_ICD\|^)\s*$\|^\s*$\| ep "; }
for K in 2 4; do
  run coarse_step_train.py --factor $K --n-seeds 20 --delay-ms 50 --no-cue --archs rnn,gru_linear,pure_rnn,mlp,lstm
  run coarse_step_train.py --factor $K --n-seeds 20 --archs rnn,gru_linear,pure_rnn,lstm
done
echo "=== $(date +%T) ALL DONE"
