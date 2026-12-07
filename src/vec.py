"""Several copies of an env stepped together, with automatic resets.

All methods talk to the env through this, with actions in [-1, 1] (scaled to the env's
action range here). On the Kolmogorov flow every copy starts from a different random
training flow (all copies reset together, because episodes have a fixed length).

`step` returns two observations:
  next_obs  the true observation after the step (what bootstrapping must use: episodes only
            end at the time limit, there are no real terminal states)
  obs       the observation to act on next (the reset observation if the episode just ended)
A reset replaces the state with `jnp.where`, so no gradient flows from one episode into the next.
"""

import jax
import jax.numpy as jnp


class VecEnv:
    def __init__(self, env, params, num_envs: int):
        self.env, self.params, self.num_envs = env, params, num_envs
        space = env.action_space(params)
        self.act_dim = space.shape[0]
        self.obs_dim = env.observation_space(params).shape[0]
        self.low = jnp.broadcast_to(jnp.asarray(space.low, jnp.float64), (self.act_dim,))
        self.high = jnp.broadcast_to(jnp.asarray(space.high, jnp.float64), (self.act_dim,))
        self.episode_steps = int(getattr(params, "max_episode_steps", getattr(params, "max_steps_in_episode", 0)))

    def scale(self, a):
        a = jnp.clip(a, -1.0, 1.0)
        return self.low + (a + 1.0) * 0.5 * (self.high - self.low)

    def reset(self, key):
        """Fresh starts for all copies. With a bank of starting flows, the copies get *distinct* flows
        (sampled without replacement), so no two parallel envs run the same episode."""
        bank = getattr(self.env, "ic_bank", None)
        if bank is not None and bank.shape[0] >= self.num_envs:
            idx = jax.random.permutation(key, bank.shape[0])[: self.num_envs]
            obs, states = jax.vmap(lambda i: self.env.reset_to(bank[i], self.params))(idx)
        else:
            obs, states = jax.vmap(self.env.reset_env, in_axes=(0, None))(jax.random.split(key, self.num_envs), self.params)
        return obs.astype(jnp.float64), states

    def step(self, key, states, actions):
        """-> next_obs, obs, states, reward, done, info (info: tke/effort when the env reports them)."""
        k_step, k_reset = jax.random.split(key)
        reset_obs, reset_states = self.reset(k_reset)  # used only by copies whose episode just ended

        def one(key, state, a, r_obs, r_state):
            next_obs, next_state, reward, done, info = self.env.step_env(key, state, self.scale(a), self.params)
            state = jax.tree_util.tree_map(lambda r, n: jnp.where(done, r, n), r_state, next_state)
            obs = jnp.where(done, r_obs, next_obs)
            info = {k: info[k] for k in ("tke", "effort") if k in info}
            return next_obs.astype(jnp.float64), obs, state, reward.astype(jnp.float64), done, info

        return jax.vmap(one)(jax.random.split(k_step, self.num_envs), states, actions, reset_obs, reset_states)
