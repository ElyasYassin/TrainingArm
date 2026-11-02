#!/bin/bash
# Retrain every 20-seed network family on the strict (reachQuality_v2.csv) split.
# Order: delay 50 first (current focus), then the conditions used in comparison figures.
set -u
cd "$(dirname "$0")"
PY="conda run --no-capture-output -n myosuite python"
run () { echo "=== $(date +%T) $*"; $PY "$@" 2>&1 | grep -v "INCLUDE\|OCL_ICD\|^)\s*$\|^\s*$"; }
run arch_cue_train.py --n-seeds 20 --delay-ms 50 --no-cue --archs rnn,gru_linear,pure_rnn,mlp,lstm
run arch_cue_train.py --n-seeds 20 --archs rnn,gru_linear,pure_rnn,lstm
run arch_cue_train.py --n-seeds 20 --delay-ms 25 --no-cue --archs rnn,gru_linear,pure_rnn,mlp,lstm
run arch_seeds.py --n-seeds 20
run arch_seeds.py --n-seeds 20 --archs lstm
run arch_cue_train.py --n-seeds 20 --delay-ms 100 --no-cue --archs rnn,gru_linear,pure_rnn,mlp
for D in 25 50 100; do run arch_cue_train.py --n-seeds 20 --delay-ms $D; done
echo "=== $(date +%T) ALL DONE"
