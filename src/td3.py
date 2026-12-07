"""TD3 (off-policy RL), pure JAX. Written from Fujimoto et al. (2018) and their reference code.

One iteration: every env takes `num_steps` steps (uniform random actions until
`learning_starts` transitions are stored, then policy + Gaussian exploration noise),
transitions go into a replay buffer, then `utd` gradient updates per collected step.
Each update:
  * critic: both Q nets regress onto r + gamma * min(Q1', Q2')(s', pi'(s') + clipped noise)
    (target-policy smoothing, clipped double-Q). s' is the *true* next observation; episodes
    only end at the time limit, so the target always bootstraps (no terminal mask).
  * every `policy_delay` critic updates: the policy ascends Q1(s, pi(s)), then the target
    nets move a fraction `tau` towards the online nets.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from src.policy import Policy, TwinQ
from src.vec import VecEnv

DEFAULTS = dict(
    num_envs=8,
    num_steps=1,  # env steps per env per iteration
    utd=1,  # gradient updates per collected env step (the reference uses 1)
    buffer_size=100_000,
    batch_size=256,
    learning_starts=1000,
    lr_policy=3e-4,
    lr_critic=3e-4,
    gamma=0.95,
    tau=0.005,
    expl_noise=0.1,
    policy_noise=0.2,
    noise_clip=0.5,
    policy_delay=2,
    hidden=(64, 64),
    critic_hidden=(256, 256),
    reward_scale=1.0,
)


class Buffer(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    next_obs: jnp.ndarray
    ptr: jnp.ndarray
    size: jnp.ndarray


def buffer_add(b: Buffer, obs, action, reward, next_obs) -> Buffer:
    n, cap = obs.shape[0], b.obs.shape[0]
    i = (b.ptr + jnp.arange(n)) % cap
    return Buffer(b.obs.at[i].set(obs), b.action.at[i].set(action), b.reward.at[i].set(reward),
                  b.next_obs.at[i].set(next_obs), (b.ptr + n) % cap, jnp.minimum(b.size + n, cap))


def critic_target(reward, next_q1, next_q2, gamma):
    return reward + gamma * jnp.minimum(next_q1, next_q2)


class TD3:
    def __init__(self, venv: VecEnv, budget: int, **cfg):
        assert venv.num_envs == cfg.get("num_envs", DEFAULTS["num_envs"])
        self.cfg = c = {**DEFAULTS, **cfg}
        self.venv = venv
        self.steps_per_iter = c["num_envs"] * c["num_steps"]
        self.grad_updates_per_iter = self.steps_per_iter * c["utd"]
        self.policy_net = Policy(venv.act_dim, tuple(c["hidden"]))
        self.critic = TwinQ(tuple(c["critic_hidden"]))
        self.tx_policy = optax.adam(c["lr_policy"])
        self.tx_critic = optax.adam(c["lr_critic"])

    def init(self, key):
        c, v = self.cfg, self.venv
        k_net, k_env, key = jax.random.split(key, 3)  # same split as PPO/BPTT: same seed -> same initial flows
        k_p, k_c = jax.random.split(k_net)
        pp = self.policy_net.init(k_p, jnp.zeros(v.obs_dim))
        pc = self.critic.init(k_c, jnp.zeros(v.obs_dim), jnp.zeros(v.act_dim))
        n = c["buffer_size"]
        buf = Buffer(jnp.zeros((n, v.obs_dim)), jnp.zeros((n, v.act_dim)), jnp.zeros(n), jnp.zeros((n, v.obs_dim)),
                     jnp.array(0), jnp.array(0))
        obs, states = v.reset(k_env)
        return dict(policy=pp, critic=pc, policy_targ=pp, critic_targ=pc, opt_p=self.tx_policy.init(pp),
                    opt_c=self.tx_critic.init(pc), buffer=buf, states=states, obs=obs, key=key, n_updates=jnp.array(0))

    def params_of(self, carry):
        return carry["policy"]

    def policy(self, policy_params):
        return lambda obs, key=None: self.policy_net.apply(policy_params, obs)

    def update(self, carry, key):
        c = self.cfg
        k_idx, k_noise = jax.random.split(key)
        b = carry["buffer"]
        idx = jax.random.randint(k_idx, (c["batch_size"],), 0, b.size)
        obs, act, rew, nobs = b.obs[idx], b.action[idx], b.reward[idx], b.next_obs[idx]

        noise = jnp.clip(c["policy_noise"] * jax.random.normal(k_noise, act.shape), -c["noise_clip"], c["noise_clip"])
        next_act = jnp.clip(self.policy_net.apply(carry["policy_targ"], nobs) + noise, -1.0, 1.0)
        tq1, tq2 = self.critic.apply(carry["critic_targ"], nobs, next_act)
        target = jax.lax.stop_gradient(critic_target(rew, tq1, tq2, c["gamma"]))

        def critic_loss(pc):
            q1, q2 = self.critic.apply(pc, obs, act)
            return ((q1 - target) ** 2).mean() + ((q2 - target) ** 2).mean(), q1.mean()

        (c_loss, q_mean), g = jax.value_and_grad(critic_loss, has_aux=True)(carry["critic"])
        upd, opt_c = self.tx_critic.update(g, carry["opt_c"], carry["critic"])
        carry = {**carry, "critic": optax.apply_updates(carry["critic"], upd), "opt_c": opt_c}

        def delayed(carry):
            def policy_loss(pp):
                return -self.critic.apply(carry["critic"], obs, self.policy_net.apply(pp, obs))[0].mean()

            p_loss, gp = jax.value_and_grad(policy_loss)(carry["policy"])
            upd, opt_p = self.tx_policy.update(gp, carry["opt_p"], carry["policy"])
            policy = optax.apply_updates(carry["policy"], upd)
            soft = lambda t, s: jax.tree_util.tree_map(lambda x, y: (1 - c["tau"]) * x + c["tau"] * y, t, s)
            return {**carry, "policy": policy, "opt_p": opt_p, "policy_targ": soft(carry["policy_targ"], policy),
                    "critic_targ": soft(carry["critic_targ"], carry["critic"])}, p_loss

        carry, p_loss = jax.lax.cond(carry["n_updates"] % c["policy_delay"] == 0, delayed,
                                     lambda carry: (carry, jnp.nan), carry)
        carry = {**carry, "n_updates": carry["n_updates"] + 1}
        return carry, (c_loss, p_loss, q_mean)

    def iteration(self, carry, _):
        c, venv = self.cfg, self.venv

        def env_step(carry, _):
            key, k_noise, k_rand, k_env = jax.random.split(carry["key"], 4)
            mean = self.policy_net.apply(carry["policy"], carry["obs"])
            noisy = jnp.clip(mean + c["expl_noise"] * jax.random.normal(k_noise, mean.shape), -1.0, 1.0)
            rand = jax.random.uniform(k_rand, mean.shape, minval=-1.0, maxval=1.0)
            action = jnp.where(carry["buffer"].size < c["learning_starts"], rand, noisy)
            next_obs, obs2, states, reward, done, info = venv.step(k_env, carry["states"], action)
            buf = buffer_add(carry["buffer"], carry["obs"], action, reward * c["reward_scale"], next_obs)
            carry = {**carry, "buffer": buf, "states": states, "obs": obs2, "key": key}
            return carry, (reward, done, info, jnp.abs(action).mean())

        carry, (reward, done, info, act_mag) = jax.lax.scan(env_step, carry, None, c["num_steps"])
        key, k_upd = jax.random.split(carry["key"])
        carry = {**carry, "key": key}

        def learn(carry):
            return jax.lax.scan(self.update, carry, jax.random.split(k_upd, self.grad_updates_per_iter))

        def wait(carry):
            z = jnp.full(self.grad_updates_per_iter, jnp.nan)
            return carry, (z, z, z)

        carry, (c_loss, p_loss, q) = jax.lax.cond(carry["buffer"].size >= c["learning_starts"], learn, wait, carry)
        metrics = {"critic_loss": jnp.nanmean(c_loss), "policy_loss": jnp.nanmean(p_loss), "q_mean": jnp.nanmean(q),
                   "action_mag": act_mag.mean()}
        return carry, dict(reward=reward, done=done, info=info, metrics=metrics)
