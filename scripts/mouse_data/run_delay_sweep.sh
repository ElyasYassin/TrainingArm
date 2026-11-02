#!/bin/bash
# Delay sweep 25 / 50 / 100 / 150 ms on the strict (reachQuality_v2.csv) split.
# Queued 2026-10-15: waits for retrain_strict.sh to finish, then
#   1. trains fb150only (20 seeds, all archs incl. LSTM) and the fb100only LSTM
#      that retrain_strict.sh leaves out
#   2. moves the analysis caches built from the legacy all-409 networks aside
#   3. feedback_sweep (dynamics, input R2, shape vs M1; trained + untrained twins)
#   4. tangling level: tangling_seed_report -> metrics_vs_untrained
# Uses the env's python directly: concurrent `conda run` calls crash.
set -u
cd "$(dirname "$0")"
PY=/c/Users/Elyas/Anaconda3/envs/myosuite/python.exe
run () { echo "=== $(date +%T) $*"; $PY "$@" 2>&1; echo "=== $(date +%T) exit $?"; }

until grep -q "ALL DONE" retrain_strict.log 2>/dev/null; do sleep 300; done
echo "=== $(date +%T) retrain_strict finished"

run arch_cue_train.py --n-seeds 20 --delay-ms 150 --no-cue --archs rnn,gru_linear,pure_rnn,mlp,lstm
run arch_cue_train.py --n-seeds 20 --delay-ms 100 --no-cue --archs lstm

mkdir -p legacy_all409
for f in feedback_sweep.json tangling_seed_cache.pkl tangling_seed_report.json \
         metrics_vs_untrained.json metrics_vs_untrained_vals.pkl tangling_compare.json; do
    [ -e "$f" ] && mv -f "$f" "legacy_all409/$f" && echo "moved $f -> legacy_all409/"
done

run feedback_sweep.py --conds kin,cue,fb25only,fb50only,fb100only,fb150only
run tangling_seed_report.py
run metrics_vs_untrained.py
echo "=== $(date +%T) DELAY SWEEP DONE"
