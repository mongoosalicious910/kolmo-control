"""Phase 1A: how long does the flow stay predictable?

1. Twin runs (Lyapunov time). From each test flow, run the flow and a copy perturbed by a
   relative amount `perturbation` (~1e-10) under the same constant action, and record their
   relative distance ||w1 - w2|| / ||w1|| every frame. In the chaotic regime it grows like
   exp(lambda t): lambda is fitted on the straight part of log(distance), between
   `fit_range` (well above round-off, well below saturation).
     lyapunov_time      = 1 / lambda   (time for errors to grow by a factor e)
     predictability_time = first time the relative distance reaches `predict_threshold`
2. Autocorrelation (decorrelation time). One long run per test flow; correlation between
   the vorticity fluctuation now and `lag` later, averaged over time and space.
     decorrelation_time = first lag at which the correlation drops below 1/e

Conditions: "zero" (no control) and "best_constant" (the best constant action for
`reference_T` from results/phase1/baselines.csv), because BPTT differentiates through a
*controlled* flow.

Outputs (results/phase1/):
  separation_<preset>.csv   condition, flow, time, rel_distance
  autocorr_<preset>.csv     condition, flow, lag, corr
  physics_<preset>.csv      one row per (condition, flow): lambda, lyapunov_time,
                            predictability_time, decorrelation_time, action

Usage: python -m src.physics --config configs/phase1_physics.yaml [--conditions zero best_constant]
"""

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from src.env import make_env
from src.results import load_config, results_path, write_table


def frames_run(env, w0, action, num_windows, fn):
    """Run `num_windows` action windows at a constant action; return fn(frame) for every frame."""
    cf = env._control_field(env.physical_action(action, env.default_params), env.default_params)

    def window(w, _):
        w, traj = env._rollout(w, None, cf)
        return w, jax.vmap(fn)(traj)

    return jax.lax.scan(window, w0, None, length=num_windows)[1].reshape(-1, *jax.eval_shape(fn, w0).shape)


def separation(env, w0, action, num_windows, perturbation, key):
    noise = jax.random.normal(key, (env.n, env.m))
    w_real = jnp.fft.irfftn(w0)
    w1 = jnp.fft.rfftn(w_real + perturbation * jnp.linalg.norm(w_real) / jnp.linalg.norm(noise) * noise)
    pair = jnp.stack([w0, w1])
    cf = env._control_field(env.physical_action(action, env.default_params), env.default_params)

    def window(p, _):
        p, traj = jax.vmap(lambda w: env._rollout(w, None, cf))(p)  # traj [2, frames, ...]
        a, b = jnp.fft.irfftn(traj[0], axes=(-2, -1)), jnp.fft.irfftn(traj[1], axes=(-2, -1))
        d = jnp.linalg.norm((a - b).reshape(a.shape[0], -1), axis=1) / jnp.linalg.norm(a.reshape(a.shape[0], -1), axis=1)
        return p, d

    return jax.lax.scan(window, pair, None, length=num_windows)[1].reshape(-1)


def fit_lyapunov(t, d, lo, hi):
    """Slope of log d on the first stretch where lo <= d <= hi. NaN if too few points."""
    start = np.argmax(d >= lo) if (d >= lo).any() else len(d)
    end = np.argmax(d > hi) if (d > hi).any() else len(d)
    if end - start < 5:
        return np.nan
    return float(np.polyfit(t[start:end], np.log(d[start:end]), 1)[0])


def autocorrelation(series):
    """series [time, space]: correlation of fluctuations vs lag, averaged over space (FFT method)."""
    x = series - series.mean(0)
    n = x.shape[0]
    f = np.fft.rfft(x, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[:n].sum(1)
    ac /= np.arange(n, 0, -1)  # unbiased: fewer pairs at long lags
    return ac / ac[0]


def load_best_constant(preset, T, penalty_type):
    path = results_path("phase1", "baselines.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df = df[(df.method == "best_constant") & (df.preset == preset) & (df.episode_steps == T) & (df.penalty_type == penalty_type)]
    return None if df.empty else df.iloc[-1][["a1", "a2", "a3", "a4"]].to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_physics.yaml")
    ap.add_argument("--conditions", nargs="*", help="override the config's conditions")
    args = ap.parse_args()
    cfg = load_config(args.config)
    preset = cfg["preset"]
    env = make_env(preset, split="test")
    unit = float(env.default_params.action_time)
    frame_dt = unit / env.frames_per_action

    sep_rows, ac_rows, summary = [], [], []
    for cond in args.conditions or cfg["conditions"]:
        if cond == "zero":
            action = np.zeros(4)
        else:
            action = load_best_constant(preset, cfg["reference_T"], cfg["penalty_type"])
            if action is None:
                print(f"skipping {cond}: no best_constant for T={cfg['reference_T']} in results/phase1/baselines.csv yet")
                continue
        action = jnp.asarray(action)
        t0 = time.time()
        n_sep = int(np.ceil(cfg["separation_time"] / unit))
        n_ac = int(np.ceil(cfg["autocorr_time"] / unit))
        sep_fn = jax.jit(lambda w, k: separation(env, w, action, n_sep, cfg["perturbation"], k))
        # space-subsampled real vorticity per frame (every 4th grid point: 256 values) keeps memory small
        ac_fn = jax.jit(lambda w: frames_run(env, w, action, n_ac, lambda x: jnp.fft.irfftn(x)[::4, ::4].reshape(-1)))
        for i, w0 in enumerate(env.ic_bank):
            d = np.asarray(sep_fn(w0, jax.random.PRNGKey(1000 + i)))
            t = (np.arange(len(d)) + 1) * frame_dt
            lam = fit_lyapunov(t, d, *cfg["fit_range"])
            reached = d >= cfg["predict_threshold"]
            t_pred = float(t[np.argmax(reached)]) if reached.any() else np.nan
            sep_rows += [dict(condition=cond, flow=i, time=tt, rel_distance=dd) for tt, dd in zip(t, d)]

            series = np.asarray(ac_fn(w0))
            ac = autocorrelation(series)
            lags = np.arange(len(ac)) * frame_dt
            below = ac < np.exp(-1)
            t_dec = float(lags[np.argmax(below)]) if below.any() else np.nan
            keep = lags <= cfg["autocorr_max_lag"]
            ac_rows += [dict(condition=cond, flow=i, lag=l, corr=c) for l, c in zip(lags[keep], ac[keep])]

            summary.append(dict(preset=preset, condition=cond, flow=i, lyapunov_exponent=lam,
                                lyapunov_time=1 / lam if lam and lam > 0 else np.nan, predictability_time=t_pred,
                                decorrelation_time=t_dec, perturbation=cfg["perturbation"],
                                a1=float(action[0]), a2=float(action[1]), a3=float(action[2]), a4=float(action[3])))
            print(f"  {cond:13s} flow {i}: lambda={lam:.3f}/time unit  Lyapunov time={summary[-1]['lyapunov_time']:.2f}  "
                  f"predictability={t_pred:.1f}  decorrelation={t_dec:.2f}", flush=True)
        s = pd.DataFrame([r for r in summary if r["condition"] == cond])
        print(f"{cond}: Lyapunov time {s.lyapunov_time.mean():.2f} ± {s.lyapunov_time.std():.2f}, "
              f"predictability {s.predictability_time.mean():.1f}, decorrelation {s.decorrelation_time.mean():.2f} "
              f"(time units; 1 local step = {unit:g})  [{time.time() - t0:.0f}s]", flush=True)

    # merge with rows from earlier runs of other conditions, so conditions can be run separately
    for name, rows in (("separation", sep_rows), ("autocorr", ac_rows), ("physics", summary)):
        path = results_path("phase1", f"{name}_{preset}.csv")
        new = pd.DataFrame(rows)
        if os.path.exists(path) and not new.empty:
            old = pd.read_csv(path)
            new = pd.concat([old[~old.condition.isin(new.condition.unique())], new], ignore_index=True)
        if not new.empty:
            write_table(path, new.to_dict("records"))


if __name__ == "__main__":
    main()
