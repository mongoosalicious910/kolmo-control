"""PPO (on-policy RL), pure JAX. Written from the PureJaxRL continuous-control recipe.

One iteration:
  1. collect `num_steps` steps from each of `num_envs` envs with the current stochastic policy
     (Gaussian around the shared Policy output, learned state-independent log-std)
  2. compute advantages with GAE. Episodes end only at the time limit (truncation), so every
     step bootstraps from the value of its *true* next observation; an episode end only stops
     the advantage from accumulating across the reset.
  3. `update_epochs` passes over the batch in `num_minibatches` minibatches: clipped surrogate
     loss, value loss, per-minibatch advantage normalisation, global grad-norm clip, linearly
     annealed learning rate; then the batch is discarded (on-policy).
"""

from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from src.policy import Policy, ValueNet
from src.vec import VecEnv

DEFAULTS = dict(
    num_envs=8,
    num_steps=25,  # rollout length per env per iteration
    update_epochs=10,
    num_minibatches=4,
    lr=3e-4,
    anneal_lr=True,
    gamma=0.95,
    gae_lambda=0.95,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.0,
    max_grad_norm=0.5,
    hidden=(64, 64),
    critic_hidden=(64, 64),
    init_log_std=-0.5,
    reward_scale=1.0,
)


class ActorCritic(nn.Module):
    act_dim: int
    hidden: tuple
    critic_hidden: tuple
    init_log_std: float

    @nn.compact
    def __call__(self, obs):
        mean = Policy(self.act_dim, self.hidden, name="policy")(obs)
        log_std = self.param("log_std", nn.initializers.constant(self.init_log_std), (self.act_dim,))
        value = ValueNet(self.critic_hidden, name="value")(obs)
        return mean, log_std, value


class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray  # sampled (unclipped) action; the env clips it
    log_prob: jnp.ndarray
    value: jnp.ndarray
    next_value: jnp.ndarray  # V(true next obs)
    reward: jnp.ndarray
    done: jnp.ndarray


def gaussian_log_prob(a, mean, log_std):
    return jnp.sum(-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def gae(rewards, values, next_values, dones, gamma, lam):
    """Advantages [T, N] for truncation-only episodes (see module docstring)."""

    def step(adv_next, x):
        r, v, nv, d = x
        delta = r + gamma * nv - v
        adv = delta + gamma * lam * (1.0 - d) * adv_next
        return adv, adv

    _, adv = jax.lax.scan(step, jnp.zeros_like(rewards[0]), (rewards, values, next_values, dones.astype(rewards.dtype)), reverse=True)
    return adv


class PPO:
    def __init__(self, venv: VecEnv, budget: int, **cfg):
        assert venv.num_envs == cfg.get("num_envs", DEFAULTS["num_envs"])
        self.cfg = c = {**DEFAULTS, **cfg}
        self.venv = venv
        self.steps_per_iter = c["num_envs"] * c["num_steps"]
        self.batch_size = self.steps_per_iter
        assert self.batch_size % c["num_minibatches"] == 0
        self.grad_updates_per_iter = c["update_epochs"] * c["num_minibatches"]
        total_updates = max(1, budget // self.steps_per_iter) * self.grad_updates_per_iter
        lr = optax.linear_schedule(c["lr"], 0.0, total_updates) if c["anneal_lr"] else c["lr"]
        self.tx = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]), optax.adam(lr, eps=1e-5))
        self.net = ActorCritic(venv.act_dim, tuple(c["hidden"]), tuple(c["critic_hidden"]), c["init_log_std"])
        self.policy_net = Policy(venv.act_dim, tuple(c["hidden"]))

    def init(self, key):
        k_net, k_env, key = jax.random.split(key, 3)
        params = self.net.init(k_net, jnp.zeros(self.venv.obs_dim))
        obs, states = self.venv.reset(k_env)
        return dict(params=params, opt=self.tx.init(params), states=states, obs=obs, key=key)

    def params_of(self, carry):
        return {"params": carry["params"]["params"]["policy"]}

    def policy(self, policy_params):
        return lambda obs, key=None: self.policy_net.apply(policy_params, obs)

    def iteration(self, carry, _):
        c, venv = self.cfg, self.venv
        params = carry["params"]

        def env_step(inner, _):
            states, obs, key = inner
            key, k_act, k_env = jax.random.split(key, 3)
            mean, log_std, value = self.net.apply(params, obs)
            action = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape)
            log_prob = gaussian_log_prob(action, mean, log_std)
            next_obs, obs2, states, reward, done, info = venv.step(k_env, states, action)
            next_value = self.net.apply(params, next_obs)[2]
            tr = Transition(obs, action, log_prob, value, next_value, reward * c["reward_scale"], done)
            return (states, obs2, key), (tr, reward, info, jnp.abs(jnp.clip(action, -1, 1)).mean())

        (states, obs, key), (traj, raw_reward, info, act_mag) = jax.lax.scan(
            env_step, (carry["states"], carry["obs"], carry["key"]), None, c["num_steps"]
        )
        adv = gae(traj.reward, traj.value, traj.next_value, traj.done, c["gamma"], c["gae_lambda"])
        targets = adv + traj.value

        def loss_fn(params, mb):
            tr, adv, target = mb
            mean, log_std, value = self.net.apply(params, tr.obs)
            log_prob = gaussian_log_prob(tr.action, mean, log_std)
            log_ratio = log_prob - tr.log_prob
            ratio = jnp.exp(log_ratio)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - c["clip_eps"], 1 + c["clip_eps"]) * adv).mean()
            v_loss = 0.5 * ((value - target) ** 2).mean()
            entropy = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
            loss = pg_loss + c["vf_coef"] * v_loss - c["ent_coef"] * entropy
            approx_kl = ((ratio - 1) - log_ratio).mean()
            clip_frac = (jnp.abs(ratio - 1) > c["clip_eps"]).mean()
            return loss, (pg_loss, v_loss, approx_kl, clip_frac)

        flat = jax.tree_util.tree_map(lambda x: x.reshape((self.batch_size,) + x.shape[2:]), (traj, adv, targets))

        def epoch(inner, _):
            params, opt, key = inner
            key, k_perm = jax.random.split(key)
            perm = jax.random.permutation(k_perm, self.batch_size)
            mbs = jax.tree_util.tree_map(lambda x: x[perm].reshape((c["num_minibatches"], -1) + x.shape[1:]), flat)

            def minibatch(po, mb):
                params, opt = po
                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
                updates, opt = self.tx.update(grads, opt, params)
                return (optax.apply_updates(params, updates), opt), aux

            (params, opt), aux = jax.lax.scan(minibatch, (params, opt), mbs)
            return (params, opt, key), aux

        (params, opt, key), (pg, vl, kl, cf) = jax.lax.scan(epoch, (params, carry["opt"], key), None, c["update_epochs"])
        metrics = {
            "pg_loss": pg.mean(), "v_loss": vl.mean(), "approx_kl": kl.mean(), "clip_frac": cf.mean(),
            "policy_std": jnp.exp(params["params"]["log_std"]).mean(), "action_mag": act_mag.mean(),
        }
        carry = dict(params=params, opt=opt, states=states, obs=obs, key=key)
        return carry, dict(reward=raw_reward, done=traj.done, info=info, metrics=metrics)
