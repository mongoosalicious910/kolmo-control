"""Phase 4 (Q4): does a trained policy actually use what it sees?

Every saved policy is evaluated on the 8 test flows twice:
  normal       the policy sees the flow as usual (same numbers as the training run's final eval)
  frozen_obs   the policy always sees the same observation: its own average observation over the
               normal test rollouts. It then outputs one fixed action, i.e. its open-loop version.
If frozen_obs scores about as well as normal, the policy's feedback is worth nothing; the gap
(normal - frozen_obs return) is what reacting to the flow buys.

Output: results/phase4_blanking/blanking.csv (one row per experiment, run, seed, condition).

Usage: python -m src.blanking --experiments phase3_T50_first phase5_T100 ...
"""

import argparse
import os
import pickle

import jax  # noqa: F401

from src.env import ROOT  # noqa: E402  (import first: enables float64)

import json  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import rollouts, summarize, test_env  # noqa: E402
from src.policy import Policy  # noqa: E402
from src.results import append_row, results_path  # noqa: E402


def trained_policies(experiments):
    """Yield (experiment, runs.csv row, test env, net, params) for every saved policy of the experiments."""
    envs = {}
    for exp in experiments:
        runs_csv = os.path.join(ROOT, "results", exp, "runs.csv")
        if not os.path.exists(runs_csv):
            print(f"skipping {exp}: no runs.csv")
            continue
        for _, r in pd.read_csv(runs_csv).drop_duplicates(["run", "seed"], keep="last").iterrows():
            ckpt = os.path.join(ROOT, "checkpoints", exp, f"{r.run}_s{r.seed}.pkl")
            if not os.path.exists(ckpt):
                continue
            with open(ckpt, "rb") as f:
                params = pickle.load(f)
            settings = json.loads(r.settings)
            key = (r.preset, int(r.episode_steps), r.penalty_type, float(r.penalty))
            env = envs.setdefault(key, test_env(*key))
            net = Policy(env.action_space(env.default_params).shape[0], tuple(settings["hidden"]))
            yield exp, r, env, net, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", required=True)
    a = ap.parse_args()
    out_csv = results_path("phase4_blanking", "blanking.csv")
    for exp, r, env, net, params in trained_policies(a.experiments):
        act = lambda obs, key=None: net.apply(params, obs)
        normal = jax.jit(lambda: rollouts(env, act))()
        mean_obs = jnp.asarray(normal["obs"]).reshape(-1, normal["obs"].shape[-1]).mean(0)
        frozen = jax.jit(lambda: rollouts(env, lambda obs, key=None: net.apply(params, mean_obs)))()
        base = dict(phase="phase4_blanking", experiment=exp, method=r.method, run=r.run, seed=int(r.seed),
                    preset=r.preset, episode_steps=int(r.episode_steps), penalty_type=r.penalty_type,
                    penalty=float(r.penalty), sim_steps=0, wall_clock_s=0.0)
        res = {}
        for cond, out in [("normal", normal), ("frozen_obs", frozen)]:
            res[cond] = s = summarize(out)
            append_row(out_csv, {**base, "condition": cond, **s})
        print(f"{exp:20s} {r.run:9s} s{r.seed}  return normal {res['normal']['return']:8.3f}  frozen "
              f"{res['frozen_obs']['return']:8.3f}  (feedback gain {res['normal']['return'] - res['frozen_obs']['return']:+.3f})"
              f"  tke {res['normal']['tke']:.3f} / {res['frozen_obs']['tke']:.3f}", flush=True)


if __name__ == "__main__":
    main()
