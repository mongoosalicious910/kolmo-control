"""BPTT (differentiable physics): backpropagate the reward through the simulator.

One iteration (= one gradient update):
  1. from the current states of `num_envs` envs, run the deterministic policy for `horizon` steps
  2. loss = -(mean reward per step over those steps and envs)
  3. differentiate the loss through the policy *and* the simulator, optionally clip the
     gradient's global norm (`grad_clip`, 0 = off), take one Adam step
Episodes continue across windows (states carry over) and reset automatically at the time
limit; a reset cuts the gradient (VecEnv uses jnp.where), so no gradient crosses episodes.
All envs start together, so windows are aligned with episode starts when the horizon
divides the episode length (checked below):
  horizon = episode length -> full-episode BPTT;  horizon < episode length -> truncated BPTT.

Diagnostics per update (the Q2 / Q3 measurements):
  grad_norm   size of the gradient before clipping
  grad_cos    (if `grad_consistency`) cosine similarity between the gradients from two disjoint
              halves of the envs (different starting flows): ~1 = consistent direction,
              ~0 = random direction. Costs a second backward pass.
  action_mag  mean |action|; ~0 means collapse to "do nothing"
Simulation steps per update: num_envs * horizon.
"""

import jax
import jax.numpy as jnp
import optax

from src.policy import Policy
from src.vec import VecEnv

DEFAULTS = dict(
    num_envs=8,
    horizon=10,
    lr=1e-3,
    grad_clip=1.0,
    grad_consistency=False,
    hidden=(64, 64),
    reward_scale=1.0,
)


def tree_dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))).real


class BPTT:
    def __init__(self, venv: VecEnv, budget: int, **cfg):
        assert venv.num_envs == cfg.get("num_envs", DEFAULTS["num_envs"])
        self.cfg = c = {**DEFAULTS, **cfg}
        self.venv = venv
        H, T = c["horizon"], venv.episode_steps
        if T and T % H != 0 and H % T != 0:
            raise ValueError(f"horizon {H} must divide the episode length {T} (or be a multiple of it) "
                             "so that windows line up with episode starts")
        if c["grad_consistency"] and c["num_envs"] % 2:
            raise ValueError("grad_consistency needs an even num_envs")
        self.steps_per_iter = c["num_envs"] * H
        self.grad_updates_per_iter = 1
        clip = [optax.clip_by_global_norm(c["grad_clip"])] if c["grad_clip"] > 0 else []
        self.tx = optax.chain(*clip, optax.adam(c["lr"]))
        self.policy_net = Policy(venv.act_dim, tuple(c["hidden"]))

    def init(self, key):
        k_net, k_env, key = jax.random.split(key, 3)
        params = self.policy_net.init(k_net, jnp.zeros(self.venv.obs_dim))
        obs, states = self.venv.reset(k_env)
        return dict(params=params, opt=self.tx.init(params), states=states, obs=obs, key=key)

    def params_of(self, carry):
        return carry["params"]

    def policy(self, policy_params):
        return lambda obs, key=None: self.policy_net.apply(policy_params, obs)

    def per_env_loss(self, params, states, obs, key):
        """-(mean reward per step) for each env [num_envs], plus the rollout (for carrying state)."""
        c = self.cfg

        def env_step(carry, k):
            states, obs = carry
            action = self.policy_net.apply(params, obs)
            _, obs, states, reward, done, info = self.venv.step(k, states, action)
            return (states, obs), (reward, done, info, jnp.abs(action).mean())

        (states, obs), (reward, done, info, act_mag) = jax.lax.scan(env_step, (states, obs), jax.random.split(key, c["horizon"]))
        loss = -(reward * c["reward_scale"]).mean(0)
        return loss, (states, obs, reward, done, info, act_mag.mean())

    def iteration(self, carry, _):
        c = self.cfg
        key, k_roll = jax.random.split(carry["key"])
        f = lambda p: self.per_env_loss(p, carry["states"], carry["obs"], k_roll)
        loss_vec, vjp, (states, obs, reward, done, info, act_mag) = jax.vjp(f, carry["params"], has_aux=True)
        n = c["num_envs"]
        metrics = {"loss": loss_vec.mean(), "action_mag": act_mag}
        if c["grad_consistency"]:
            half = (jnp.arange(n) < n // 2).astype(loss_vec.dtype)
            (g_a,) = vjp(half / (n // 2))
            (g_b,) = vjp((1 - half) / (n - n // 2))
            grads = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), g_a, g_b)
            metrics["grad_cos"] = tree_dot(g_a, g_b) / (optax.global_norm(g_a) * optax.global_norm(g_b) + 1e-30)
        else:
            (grads,) = vjp(jnp.ones(n) / n)
        metrics["grad_norm"] = optax.global_norm(grads)
        updates, opt = self.tx.update(grads, carry["opt"], carry["params"])
        params = optax.apply_updates(carry["params"], updates)
        carry = dict(params=params, opt=opt, states=states, obs=obs, key=key)
        return carry, dict(reward=reward, done=done, info=info, metrics=metrics)
