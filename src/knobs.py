"""How does each trained policy set the 4 knobs? (Explains effort differences between methods.)

Every saved policy runs on the 8 test flows; per knob we record
  mean        average setting (a policy that acts like a constant sits at its constant here)
  abs_mean    average size, |a|: what the L1 effort penalty charges for
  time_std    how much the knob moves within an episode (0 for a fixed setting)
in policy units [-1, 1] (the env multiplies by max_amp). The best constant's knobs are in
results/phase1/baselines.csv (a1..a4) in the same units.

Output: results/phase4_knobs/knobs.csv (one row per experiment, run, seed, knob)
Usage: python -m src.knobs --experiments phase3_T50_first phase5_T100 ...
"""

import argparse

import jax
import numpy as np

from src.blanking import trained_policies
from src.evaluate import rollouts
from src.results import append_row, results_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", required=True)
    a = ap.parse_args()
    out_csv = results_path("phase4_knobs", "knobs.csv")
    for exp, r, env, net, params in trained_policies(a.experiments):
        space = env.action_space(env.default_params)
        assert np.allclose(space.low, -1) and np.allclose(space.high, 1), "policy units != env units"
        acts = np.asarray(jax.jit(lambda: rollouts(env, lambda obs, key=None: net.apply(params, obs)))()["action"])
        # acts: [flows, T, knobs]
        for k in range(acts.shape[-1]):
            x = acts[..., k]
            append_row(out_csv, dict(phase="phase4_knobs", experiment=exp, method=r.method, run=r.run, seed=int(r.seed),
                                     preset=r.preset, episode_steps=int(r.episode_steps), penalty_type=r.penalty_type,
                                     penalty=float(r.penalty), knob=k + 1, mean=float(x.mean()),
                                     abs_mean=float(np.abs(x).mean()), time_std=float(x.std(axis=1).mean()),
                                     sim_steps=0, wall_clock_s=0.0))
        print(f"{exp:20s} {r.run:9s} s{r.seed}  knob means " + " ".join(f"{m:+.2f}" for m in acts.mean((0, 1))), flush=True)


if __name__ == "__main__":
    main()
