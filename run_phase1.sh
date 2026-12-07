#!/bin/bash
# Phase 1 overnight run (local preset, L1 penalty, Mac CPU). Expected: ~2-4 hours.
#   1. physics, no control                 (~5 min)
#   2. baselines for T = 25, 50, 100, 200  (most of the time)
#   3. physics under the best constant for T = 50
#   4. figures
# Run from the project folder:   ./run_phase1.sh
# The Mac is kept awake (caffeinate) until it finishes; progress: tail -f logs/phase1.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
PY=.venv/bin/python
export PYTHONWARNINGS=ignore

caffeinate -i bash -c "
set -euo pipefail
[ -f data/local/ic_bank.npz ] || $PY -m src.bank --preset local
echo '=== physics: zero ===';                 $PY -m src.physics   --config configs/phase1_physics.yaml --conditions zero
echo '=== baselines ===';                     $PY -m src.baselines --config configs/phase1_baselines.yaml
echo '=== physics: best constant ===';        $PY -m src.physics   --config configs/phase1_physics.yaml --conditions best_constant
echo '=== figures ===';                       $PY figures/phase1_physics.py && $PY figures/phase1_baselines.py
echo \"=== done \$(date) ===\"
" 2>&1 | tee logs/phase1.log
