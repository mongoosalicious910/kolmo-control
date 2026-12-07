"""Train PPO, TD3 or BPTT from an experiment config. The one entry point for every training run.

Config (YAML):
  experiment: phase15_pendulum          # output folder name
  env: {name: kolmo, preset: local, episode_steps: 50, penalty_type: l1, penalty: 0.1}
       or {name: pendulum}
  budget: 12000                         # simulation steps per run (summed over parallel envs)
  evals: 8                              # evaluation points along training (plus one at step 0)
  seeds: [0, 1, 2]
  runs:                                 # run name -> method + agent settings
    ppo:      {method: ppo,  agent: {init_log_std: -0.5}}
    bptt_h10: {method: bptt, agent: {horizon: 10}}

Outputs (per run name and seed):
  results/<experiment>/runs.csv         one standard row (src/results.py) with the final test evaluation
  results/<experiment>/curves.csv       one row per evaluation point: sim_steps, grad_updates,
                                        train/eval wall-clock, test metrics, training metrics
  results/<experiment>/iters/<run>_s<seed>.csv   per-iteration training metrics (grad_norm, grad_cos, ...)
  checkpoints/<experiment>/<run>_s<seed>.pkl     final policy parameters (for Phase 4)
Simulation steps spent on evaluation are not counted in sim_steps (evaluation is measurement).
wall_clock_s / train_time_s exclude compilation (compile_time_s) and evaluation (eval_time_s).
The same seed gives every method the same initial training flows (the env key is split the same way).

Usage:
  python -m src.train --config configs/phase15_pendulum.yaml [--runs ppo] [--seeds 0] [--budget N] [--experiment NAME]
"""

import argparse
import os
import pickle
import time

import jax  # noqa: F401  (src.env sets jax_enable_x64 on import)

from src.env import ROOT, make_env  # noqa: E402  (import first: enables float64)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import bptt, ppo, td3  # noqa: E402
from src.bptt import BPTT  # noqa: E402
from src.evaluate import make_evaluator, test_env  # noqa: E402
from src.pendulum import make_pendulum, make_pendulum_evaluator  # noqa: E402
from src.ppo import PPO  # noqa: E402
from src.results import append_row, load_config, results_path, write_table  # noqa: E402
from src.td3 import TD3  # noqa: E402
from src.vec import VecEnv  # noqa: E402

METHODS = {"ppo": PPO, "td3": TD3, "bptt": BPTT}
DEFAULTS = {"ppo": ppo.DEFAULTS, "td3": td3.DEFAULTS, "bptt": bptt.DEFAULTS}


def build_env(env_cfg, num_envs):
    """-> (VecEnv for training, evaluator factory: policy_from_params -> fn(params) -> dict, row fields)."""
    if env_cfg["name"] == "pendulum":
        env, params = make_pendulum()
        return VecEnv(env, params, num_envs), lambda pfp: make_pendulum_evaluator(env, params, pfp), \
            dict(preset="pendulum", episode_steps=int(params.max_steps_in_episode))
    kw = dict(max_episode_steps=env_cfg["episode_steps"], penalty_type=env_cfg.get("penalty_type", "l1"),
              penalty=env_cfg.get("penalty", 0.1))
    train = make_env(env_cfg["preset"], split="train", **kw)
    test = test_env(env_cfg["preset"], env_cfg["episode_steps"], kw["penalty_type"], kw["penalty"])
    return VecEnv(train, train.default_params, num_envs), lambda pfp: make_evaluator(test, pfp), \
        dict(preset=env_cfg["preset"], episode_steps=env_cfg["episode_steps"], penalty_type=kw["penalty_type"],
             penalty=kw["penalty"])


class EpisodeTracker:
    """Returns of completed training episodes from per-step [steps, num_envs] rewards and dones."""

    def __init__(self, n):
        self.running = np.zeros(n)

    def add(self, rewards, dones):
        finished = []
        for r, d in zip(rewards, dones):
            self.running += r
            finished.extend(self.running[d].tolist())
            self.running[d] = 0.0
        return finished


def train_one(cfg, run_name, seed, budget, experiment):
    run = cfg["runs"][run_name]
    method = run["method"]
    agent_cfg = dict(run.get("agent", {}))
    num_envs = agent_cfg.get("num_envs", DEFAULTS[method]["num_envs"])
    agent_cfg["num_envs"] = num_envs
    venv, evaluator_for, row_env = build_env(cfg["env"], num_envs)
    agent = METHODS[method](venv, budget, **agent_cfg)
    evaluate = evaluator_for(agent.policy)

    total_iters = max(1, budget // agent.steps_per_iter)  # same rounding as PPO's learning-rate schedule
    bounds = sorted({max(1, round(k * total_iters / cfg["evals"])) for k in range(1, cfg["evals"] + 1)})
    lengths = np.diff([0] + bounds).tolist()
    run_id = f"{run_name}_s{seed}"
    print(f"[{experiment}/{run_id}] {method}: {total_iters} iterations x {agent.steps_per_iter} sim steps = "
          f"{total_iters * agent.steps_per_iter} (budget {budget}), {len(bounds)} evals  agent={agent.cfg}", flush=True)

    curves_csv = results_path(experiment, "curves.csv")
    common = dict(phase=experiment, method=method, run=run_name, seed=seed, **row_env)
    carry = agent.init(jax.random.PRNGKey(seed))
    # compile before the clock starts, so train time is comparable across methods (compile time logged apart)
    t0 = time.time()
    chunks = {n: jax.jit(lambda carry, n=n: jax.lax.scan(agent.iteration, carry, None, n)).lower(carry).compile()
              for n in set(lengths)}
    compile_time = time.time() - t0
    tracker = EpisodeTracker(num_envs)
    iter_rows, train_time, eval_time, it = [], 0.0, 0.0, 0

    def grad_updates(carry, it):  # TD3 counts its own (none during warm-up)
        return int(carry["n_updates"]) if "n_updates" in carry else it * agent.grad_updates_per_iter

    def log_eval(extra):
        nonlocal eval_time
        t0 = time.time()
        ev = evaluate(agent.params_of(carry))
        eval_time += time.time() - t0
        row = {**common, "iteration": it, "sim_steps": it * agent.steps_per_iter,
               "grad_updates": grad_updates(carry, it), "train_time_s": train_time, "eval_time_s": eval_time,
               **{f"eval_{k}": v for k, v in ev.items()}, **extra}
        append_row(curves_csv, row)
        return ev

    ev = log_eval({})
    print(f"  step {0:8d}  eval {fmt(ev)}", flush=True)
    for n in lengths:
        t0 = time.time()
        carry, out = chunks[n](carry)
        jax.block_until_ready(carry)
        train_time += time.time() - t0
        rewards = np.asarray(out["reward"]).reshape(-1, num_envs)
        dones = np.asarray(out["done"]).reshape(-1, num_envs)
        finished = tracker.add(rewards, dones)
        metrics = {k: np.asarray(v) for k, v in out["metrics"].items()}
        info = {k: np.asarray(v) for k, v in out["info"].items()}
        for j in range(n):
            iter_rows.append({"iteration": it + j + 1, "sim_steps": (it + j + 1) * agent.steps_per_iter,
                              **{k: float(v[j]) for k, v in metrics.items()},
                              **{f"train_{k}": float(v[j].mean()) for k, v in info.items()}})
        it += n
        extra = {"train_episode_return": float(np.mean(finished)) if finished else np.nan, "train_episodes": len(finished),
                 **{f"train_{k}": float(np.nanmean(v)) for k, v in metrics.items()},
                 **{f"train_{k}": float(v.mean()) for k, v in info.items()}}
        ev = log_eval(extra)
        print(f"  step {it * agent.steps_per_iter:8d}  train ret {extra['train_episode_return']:9.2f}  eval {fmt(ev)}  "
              f"{fmt_metrics(metrics)}  [{train_time:.0f}s train]", flush=True)

    write_table(results_path(experiment, "iters", f"{run_id}.csv"), iter_rows)
    ckpt = os.path.join(ROOT, "checkpoints", experiment, f"{run_id}.pkl")
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    with open(ckpt, "wb") as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, agent.params_of(carry)), f)
    append_row(results_path(experiment, "runs.csv"), {
        **common, **ev, "sim_steps": it * agent.steps_per_iter, "grad_updates": grad_updates(carry, it),
        "wall_clock_s": train_time, "eval_time_s": eval_time, "compile_time_s": compile_time,
        "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in agent.cfg.items()},
    })
    print(f"  done: {it * agent.steps_per_iter} sim steps, {train_time:.0f}s training -> {ckpt}", flush=True)


def fmt(ev):
    keys = ("tke", "effort", "return") if "tke" in ev else ("return",)
    return " ".join(f"{k} {ev[k]:.3f}" for k in keys)


def fmt_metrics(m):
    keys = [k for k in ("grad_norm", "grad_cos", "action_mag", "policy_std", "q_mean") if k in m]
    return " ".join(f"{k} {np.nanmedian(m[k]):.3g}" for k in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="*", help="run names from the config (default: all)")
    ap.add_argument("--seeds", nargs="*", type=int, help="override the config's seeds")
    ap.add_argument("--budget", type=int, help="override the config's budget (e.g. for smoke tests)")
    ap.add_argument("--experiment", help="override the output folder name")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for run_name in args.runs or list(cfg["runs"]):
        for seed in args.seeds if args.seeds is not None else cfg["seeds"]:
            budget = args.budget or cfg["runs"][run_name].get("budget", cfg["budget"])
            train_one(cfg, run_name, seed, budget, args.experiment or cfg["experiment"])


if __name__ == "__main__":
    main()
