"""Build the bank of turbulent starting flows (initial conditions) for a preset.

Each trajectory starts from a randomly perturbed sin(x)cos(y), runs uncontrolled for
~100 time units of spin-up, then a snapshot is taken every ~5 time units (train) or
~10 time units (test, from an independent trajectory). Also computes the normalisation
constants the env needs:
  tke_ref   = mean uncontrolled TKE after spin-up (so reward ~ -1 means "no control")
  obs_scale = mean raw observation over the train snapshots

Outputs:
  data/<preset>/ic_bank.npz                    (train, test, tke_ref, obs_scale)
  results/phase0/uncontrolled_<preset>.csv     (TKE time series of the bank trajectories)

Usage: python -m src.bank --preset local
"""

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from src.env import PRESETS, ROOT, bank_path, make_env

SPINUP_TIME = 100.0
TRAIN_TRAJ, TRAIN_PER_TRAJ, TRAIN_EVERY = 2, 32, 5.0
TEST_PER_TRAJ, TEST_EVERY = 8, 10.0
TEST_SEED = 100


def perturbed_ic(env, key, noise=0.1):
    w_real = jnp.fft.irfftn(env.flow.initialize_state()) + noise * jax.random.normal(key, (env.n, env.m))
    return jnp.fft.rfftn(w_real)


def uncontrolled_run(env, w0, num_windows):
    """Run `num_windows` action windows with no control. Returns (state after each window, mean TKE per window)."""

    @jax.jit
    def run(w):
        def one(w, _):
            w, traj = env._rollout(w)
            return w, (w, jnp.mean(jax.vmap(env.tke)(traj)))

        return jax.lax.scan(one, w, None, length=num_windows)[1]

    ws, tke = run(w0)
    return ws, np.asarray(tke)


def build(preset: str):
    cfg = PRESETS[preset]
    unit = cfg["action_time"]
    env = make_env(preset, bank=False)
    spinup = int(np.ceil(SPINUP_TIME / unit))
    rows, train = [], []
    plan = [(seed, "train", TRAIN_PER_TRAJ, max(1, int(TRAIN_EVERY / unit))) for seed in range(TRAIN_TRAJ)]
    plan.append((TEST_SEED, "test", TEST_PER_TRAJ, max(1, int(TEST_EVERY / unit))))
    test = None
    for seed, split, count, every in plan:
        t0 = time.time()
        ws, tke = uncontrolled_run(env, perturbed_ic(env, jax.random.PRNGKey(seed)), spinup + count * every)
        snaps = np.asarray(ws[spinup + every - 1 :: every][:count])
        if split == "train":
            train.append(snaps)
        else:
            test = snaps
        rows += [dict(preset=preset, traj_seed=seed, split=split, time=(i + 1) * unit, tke=float(v), spinup=i < spinup)
                 for i, v in enumerate(tke)]
        print(f"  {split} trajectory seed={seed}: {len(snaps)} snapshots, "
              f"TKE after spin-up {tke[spinup:].mean():.3f} ± {tke[spinup:].std():.3f}  [{time.time() - t0:.0f}s]", flush=True)

    train = np.concatenate(train)
    df = pd.DataFrame(rows)
    tke_ref = float(df[~df.spinup].tke.mean())
    raw_obs = jax.vmap(lambda w: env._trajectory_mean_obs(w[None]))(jnp.asarray(train))
    obs_scale = float(jnp.mean(raw_obs))

    os.makedirs(os.path.dirname(bank_path(preset)), exist_ok=True)
    np.savez(bank_path(preset), train=train, test=test, tke_ref=tke_ref, obs_scale=obs_scale)
    out = os.path.join(ROOT, "results", "phase0", f"uncontrolled_{preset}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  tke_ref={tke_ref:.4f}  obs_scale={obs_scale:.4f}  train={train.shape[0]} test={test.shape[0]}")
    print(f"  wrote {bank_path(preset)} and {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="local", choices=list(PRESETS))
    build(ap.parse_args().preset)
