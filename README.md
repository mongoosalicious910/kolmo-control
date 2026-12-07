# kolmo-control

PPO vs TD3 vs BPTT for reducing turbulence (TKE) in HydroGym's 2D Kolmogorov flow.
Plan and lessons from the first project: [HANDOFF.md](HANDOFF.md).

## Setup
```
/opt/homebrew/bin/python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.bank --preset local        # starting-flow bank -> data/local/ic_bank.npz
.venv/bin/python -m pytest tests/test_env.py -v    # Phase 0 checks (~1.5 min)
```

## Rules
One env wrapper ([src/env.py](src/env.py)), one evaluation ([src/evaluate.py](src/evaluate.py), 8 held-out test flows),
one results format ([src/results.py](src/results.py), CSV rows), figures only from CSVs ([figures/](figures/)),
one config per experiment ([configs/](configs/)).

## Question → config → output
| phase | question | config | results | figure |
|---|---|---|---|---|
| 0 | simulator correct, controllable, differentiable? | – | tests/test_env.py, results/phase0/ | – |
| 1A | flow's predictability time (Q2 reference) | configs/phase1_physics.yaml | results/phase1/physics_local.csv | figures/phase1_physics.py |
| 1B | zero + best constant per episode length (Q3, Q4, Q5 bars) | configs/phase1_baselines.yaml | results/phase1/baselines.csv | figures/phase1_baselines.py |
| 1.5 | do the methods work? (known answers on Pendulum) | configs/phase15_pendulum.yaml | results/phase15_pendulum/ | figures/phase15_pendulum.py |
| 1.5 | plumbing on the flow (not a result) | configs/phase15_kolmo_smoke.yaml | results/phase15_kolmo_smoke/ | – |
| 3 (first) | first learning curves at T = 50, seeds 0-2 (td3_big seed 0 only); TD3 size check | configs/phase3_T50_first.yaml | results/phase3_T50_first/ | figures/phase3_curves.py |
| 2 (CPU) | BPTT horizon H = 5 / 25 / 50 at T = 50 (Q2, Q3) | configs/phase2_horizon_T50.yaml | results/phase2_horizon_T50/ | figures/phase2_horizon.py (H = 5/10/25/50 + gradient diagnostics) |
| 1A+ | controlled predictability (200-unit twin runs) | configs/phase1_physics_long.yaml | results/phase1/physics_local.csv | figures/phase1_physics.py |
| 4 | observation blanking: does a policy use what it sees? (Q4) | – (src/blanking.py) | results/phase4_blanking/blanking.csv | – |
| 4 | how each policy sets the 4 knobs vs the best constant | – (src/knobs.py) | results/phase4_knobs/knobs.csv | figures/phase4_knobs.py |
| 3, 5 | learning curves per simulation step / update / minute (Q1) | – | results/<exp>/curves.csv | figures/phase3_clocks.py --experiment <exp> |
| 5 | three methods at T = 100 and T = 200, one seed (Q5) | configs/phase5_T100.yaml, configs/phase5_T200.yaml | results/phase5_T100/, results/phase5_T200/ | figures/phase3_curves.py --experiment phase5_T100 |

Phase 1 in one go (overnight on a Mac CPU): `./run_phase1.sh`  
Phases 2 (CPU), 3 seeds, 4, 5 in one go (4 parallel lanes, ~7 h): `./run_overnight.sh`

## Methods (Phase 1.5)
[src/policy.py](src/policy.py) one 64x64 policy network for all three methods ·
[src/ppo.py](src/ppo.py) on-policy RL (PureJaxRL recipe) · [src/td3.py](src/td3.py) off-policy RL (Fujimoto et al. 2018) ·
[src/bptt.py](src/bptt.py) backprop through the solver, with gradient size / consistency / action-size diagnostics ·
[src/vec.py](src/vec.py) parallel envs with auto-reset · [src/train.py](src/train.py) the one training entry point:
```
.venv/bin/python -m pytest tests/test_agents.py -v                       # method math vs independent calculations
.venv/bin/python -m src.train --config configs/phase15_pendulum.yaml     # every method vs known Pendulum scores
```
