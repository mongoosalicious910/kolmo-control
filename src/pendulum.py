"""Pendulum-v1 (gymnax) for checking the learning methods on a task with known answers.

gymnax applies `stop_gradient` to the next observation and state, so BPTT through it
silently gets zero gradients (HANDOFF.md section 2). `DiffPendulum` is the same
transition without the stop_gradient; every method uses it, so all three see the same env.

Reference returns per 200-step episode: random ~ -1200, solved ~ -150.
"""

import jax
import jax.numpy as jnp
from gymnax.environments.classic_control.pendulum import EnvParams, EnvState, Pendulum, angle_normalize


class DiffPendulum(Pendulum):
    def step_env(self, key, state: EnvState, action, params: EnvParams):
        u = jnp.clip(action, -params.max_torque, params.max_torque)
        reward = -(angle_normalize(state.theta) ** 2 + 0.1 * state.theta_dot**2 + 0.001 * (u**2))
        reward = reward.squeeze()
        newthdot = state.theta_dot + (3 * params.g / (2 * params.l) * jnp.sin(state.theta) + 3.0 / (params.m * params.l**2) * u) * params.dt
        newthdot = jnp.clip(newthdot, -params.max_speed, params.max_speed)
        newth = state.theta + newthdot * params.dt
        state = EnvState(theta=newth.squeeze(), theta_dot=newthdot.squeeze(), last_u=u.reshape(), time=state.time + 1)
        done = self.is_terminal(state, params)
        return self.get_obs(state), state, reward, done, {"discount": self.discount(state, params)}


def make_pendulum():
    env = DiffPendulum()
    return env, env.default_params


def make_pendulum_evaluator(env, params, policy_from_params, num_starts: int = 32, seed: int = 12345):
    """fn(policy params) -> deterministic mean return from `num_starts` fixed start states (compiled once)."""
    keys = jax.random.split(jax.random.PRNGKey(seed), num_starts)

    def returns(pp):
        policy_fn = policy_from_params(pp)

        def one(key):
            obs, state = env.reset_env(key, params)

            def body(carry, _):
                obs, state = carry
                a = jnp.clip(policy_fn(obs.astype(jnp.float64)), -1.0, 1.0) * params.max_torque
                obs, state, r, _, _ = env.step_env(None, state, a, params)
                return (obs, state), r

            return jax.lax.scan(body, (obs, state), None, params.max_steps_in_episode)[1].sum()

        return jax.vmap(one)(keys)

    run = jax.jit(returns)

    def evaluate(pp):
        r = run(pp)
        return {"return": float(r.mean()), "return_std": float(r.std())}

    return evaluate
