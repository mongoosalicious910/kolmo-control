"""Phase 1B: zero action and best constant action, for every episode length T.

The best constant is searched on training flows and reported on the 8 test flows, the
same split the learning methods use. The search is derivative-free over the *full*
episode (gradients through 200 chaotic steps are exactly what Q2 says are unreliable):
  1. grid over knob 1 (the knob with almost all of the effect), knobs 2-4 at 0
  2. refine knob 1 around the best grid point
  3. compass search on knobs 2-4 (try +-step on each, keep improvements, halve the step)
The objective is the mean episode return (TKE term + effort penalty), i.e. what every
learning method maximises.

Outputs:
  results/phase1/baselines.csv     one row per (preset, T, penalty, baseline)
  results/phase1/search_<preset>_<penalty>.csv  every action tried (train flows)

Usage: python -m src.baselines --config configs/phase1_baselines.yaml
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.env import make_env, rollout_policy
from src.evaluate import constant_policy, evaluate, test_env
from src.results import append_row, load_config, results_path, write_table


def make_scorer(env, flows):
    """Mean episode return (and TKE, effort) on `flows` for a batch of constant actions."""

    @jax.jit
    def score(actions):
        def one(a):
            out = jax.vmap(lambda w: rollout_policy(env, lambda o, k: a, w)[0])(flows)
            return out["reward"].sum(-1).mean(), out["tke"].mean(), out["effort"].mean()

        return jax.lax.map(one, actions)

    return score


class Search:
    """Keeps every evaluated action, the best one so far, and the simulation-step count."""

    def __init__(self, score, steps_per_action, log):
        self.score, self.steps_per_action, self.log = score, steps_per_action, log
        self.best_a, self.best_r, self.sim_steps = None, -np.inf, 0

    def try_actions(self, actions, stage):
        actions = np.clip(np.atleast_2d(actions), -1.0, 1.0)
        ret, tke, eff = (np.asarray(x) for x in self.score(jnp.asarray(actions)))
        self.sim_steps += len(actions) * self.steps_per_action
        for a, r, t, e in zip(actions, ret, tke, eff):
            self.log.append(dict(stage=stage, a1=a[0], a2=a[1], a3=a[2], a4=a[3], train_return=r, train_tke=t, train_effort=e))
            if r > self.best_r:
                self.best_a, self.best_r = a.copy(), float(r)
        return ret


def best_constant(score, steps_per_action, cfg, log, T):
    s = Search(score, steps_per_action, log)
    grid = np.linspace(-1, 1, cfg["knob1_grid_points"])
    s.try_actions(np.stack([np.array([g, 0, 0, 0]) for g in grid]), f"T{T}:knob1_grid")
    spacing = grid[1] - grid[0]
    for frac in (0.5, 0.25):
        s.try_actions(np.stack([s.best_a + d * np.eye(4)[0] for d in (-frac * spacing, frac * spacing)]), f"T{T}:knob1_refine")
    step = cfg["compass_step"]
    for _ in range(cfg["compass_rounds"]):
        before = s.best_r
        cands = [s.best_a + sgn * step * np.eye(4)[i] for i in (1, 2, 3) for sgn in (-1, 1)]
        s.try_actions(np.stack(cands), f"T{T}:compass_step{step:g}")
        if s.best_r <= before:
            step /= 2
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_baselines.yaml")
    ap.add_argument("--episode-steps", type=int, nargs="*", help="override the config's list of T")
    args = ap.parse_args()
    cfg = load_config(args.config)
    preset, ptype, lam = cfg["preset"], cfg["penalty_type"], cfg["penalty"]
    out_csv = results_path("phase1", "baselines.csv")
    log = []

    for T in args.episode_steps or cfg["episode_steps"]:
        t0 = time.time()
        train = make_env(preset, split="train", max_episode_steps=T, penalty_type=ptype, penalty=lam)
        flows = train.ic_bank[:: max(1, len(train.ic_bank) // cfg["search_flows"])][: cfg["search_flows"]]
        score = make_scorer(train, flows)
        search = best_constant(score, len(flows) * T, cfg, log, T)
        test = test_env(preset, T, ptype, lam)
        common = dict(phase="phase1", preset=preset, episode_steps=T, penalty_type=ptype, penalty=lam, seed=0)

        zero = evaluate(test, constant_policy(np.zeros(4)))
        append_row(out_csv, {**common, "method": "zero", **zero, "sim_steps": 0, "wall_clock_s": 0.0,
                             "a1": 0.0, "a2": 0.0, "a3": 0.0, "a4": 0.0, "settings": {}})
        best = evaluate(test, constant_policy(search.best_a))
        a = search.best_a
        append_row(out_csv, {**common, "method": "best_constant", **best, "sim_steps": search.sim_steps,
                             "wall_clock_s": time.time() - t0, "a1": a[0], "a2": a[1], "a3": a[2], "a4": a[3],
                             "settings": {"search_flows": len(flows), "train_return": search.best_r,
                                          **{k: cfg[k] for k in ("knob1_grid_points", "compass_step", "compass_rounds")}}})
        write_table(results_path("phase1", f"search_{preset}_{ptype}.csv"), log)
        print(f"T={T:4d}  zero: TKE {zero['tke']:.3f}   best constant {np.round(a, 3)}: TKE {best['tke']:.3f} "
              f"effort {best['effort']:.3f} return {best['return']:.2f}   [{time.time() - t0:.0f}s, {search.sim_steps} sim steps]",
              flush=True)


if __name__ == "__main__":
    main()
