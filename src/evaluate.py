"""Held-out evaluation: the only source of reported numbers.

Every controller (constant action, PPO, TD3, BPTT) is scored the same way: a deterministic
rollout of `episode_steps` steps from each of the 8 test flows of the preset's bank.
"""

import jax
import jax.numpy as jnp
import numpy as np

from src.env import KolmoEnv, make_env, rollout_policy


def test_env(preset: str, episode_steps: int, penalty_type: str = "l1", penalty: float = 0.1) -> KolmoEnv:
    return make_env(preset, split="test", max_episode_steps=episode_steps, penalty_type=penalty_type, penalty=penalty)


def rollouts(env: KolmoEnv, policy_fn, flows=None):
    """Per-step outputs [num_flows, T] of `policy_fn(obs, key) -> action` from each flow (default: env's bank)."""
    flows = env.ic_bank if flows is None else flows
    out, _ = jax.vmap(lambda w: rollout_policy(env, policy_fn, w))(flows)
    return out


def summarize(out) -> dict:
    tke_per_flow = np.asarray(out["tke"]).mean(-1)
    return {
        "tke": float(tke_per_flow.mean()),
        "tke_std": float(tke_per_flow.std()),
        "effort": float(np.asarray(out["effort"]).mean()),
        "return": float(np.asarray(out["reward"]).sum(-1).mean()),
        # how much the action changes within an episode (0 for an open-loop constant)
        "action_time_std": float(np.asarray(out["action"]).std(axis=1).mean()),
    }


def evaluate(env: KolmoEnv, policy_fn) -> dict:
    """Summary metrics of `policy_fn` on the env's (test) flows."""
    return summarize(jax.jit(lambda: rollouts(env, policy_fn))())


def make_evaluator(env: KolmoEnv, policy_from_params):
    """fn(params) -> summary dict, compiled once (for evaluating during training)."""
    run = jax.jit(lambda params: rollouts(env, policy_from_params(params)))
    return lambda params: summarize(run(params))


def constant_policy(action):
    a = jnp.asarray(action, dtype=jnp.float64)
    return lambda obs, key: a
