#!/bin/bash
# Overnight batch (Mac CPU, ~8 h): four independent lanes run side by side (each training
# process uses ~2 of the 10 cores). Each lane writes to its own results folder and log, so they
# never touch the same file. Within a lane, the most important runs go first.
#   A  more seeds at T = 50 (Q1, Q4: is the method comparison robust?)  -> results/phase3_T50_first/
#   B  BPTT horizon sweep at T = 50 (Q2, Q3), then controlled physics     -> results/phase2_horizon_T50/
#   C  all three methods at T = 100 (Q5)                                  -> results/phase5_T100/
#   D  all three methods at T = 200 (Q5)                                  -> results/phase5_T200/
# Then: observation blanking of every trained policy (Q4) and all figures.
# Caveat: lanes share the CPU, so wall-clock times from tonight are inflated and not comparable
# across lanes; per-simulation-step results are unaffected. Clean timings: phase3_T50_first seed 0.
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p logs
echo "start $(date)" > logs/overnight.log

( $PY -m src.train --config configs/phase3_T50_first.yaml --runs ppo td3 bptt_h10 --seeds 1
  $PY -m src.train --config configs/phase3_T50_first.yaml --runs ppo td3 bptt_h10 --seeds 2
) > logs/laneA_seeds.log 2>&1 &
( $PY -m src.train --config configs/phase2_horizon_T50.yaml
  $PY -m src.physics --config configs/phase1_physics_long.yaml --conditions best_constant
) > logs/laneB_horizon.log 2>&1 &
$PY -m src.train --config configs/phase5_T100.yaml > logs/laneC_T100.log 2>&1 &
$PY -m src.train --config configs/phase5_T200.yaml > logs/laneD_T200.log 2>&1 &
wait
echo "training done $(date)" >> logs/overnight.log

$PY -m src.blanking --experiments phase3_T50_first phase2_horizon_T50 phase5_T100 phase5_T200 > logs/blanking.log 2>&1
for e in phase3_T50_first phase2_horizon_T50 phase5_T100 phase5_T200; do $PY figures/phase3_curves.py --experiment $e; done >> logs/overnight.log 2>&1
$PY figures/phase1_physics.py >> logs/overnight.log 2>&1
echo "all done $(date)" >> logs/overnight.log
