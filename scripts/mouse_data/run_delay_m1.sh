#!/bin/bash
# Delay 100 / 150 vs delay 50 correspondence with M1. Waits for rerun_strict.sh
# (which rebuilds delay50_cca.json on the strict networks), then runs the same
# CCA/RSA pipeline for fb100only and fb150only and the paired comparison.
set -u
cd "$(dirname "$0")"
PY=/c/Users/Elyas/Anaconda3/envs/myosuite/python.exe
until grep -q "ALL DONE" rerun_strict.log 2>/dev/null; do sleep 120; done
for c in fb100only fb150only; do
  echo "=== $(date +%T) delay50_cca --cond $c"
  $PY delay50_cca.py --cond $c > delay${c:2:-4}_cca.log 2>&1; echo "    exit $?"
done
echo "=== $(date +%T) delay_sweep_m1"
$PY delay_sweep_m1.py > delay_sweep_m1.log 2>&1; echo "    exit $?"
echo "=== $(date +%T) ALL DONE"
