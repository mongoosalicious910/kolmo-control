"""Unit tests of the learning methods' core math, each against an independent calculation.

Run: .venv/bin/python -m pytest tests/test_agents.py -v      (fast; uses Pendulum only)
"""

import jax

jax.config.update("jax_enable_x64", True)

import dataclasses

import gymnax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from src.bptt import BPTT
from src.pendulum import make_pendulum
from src.policy import Policy
from src.ppo import PPO, gae, gaussian_log_prob
from src.td3 import TD3, Buffer, buffer_add
from src.vec import VecEnv

# ── environment pieces ──────────────────────────────────────────────────────


def test_diff_pendulum_matches_gymnax_and_has_gradients():
    ours, params = make_pendulum()
    ref = gymnax.environments.classic_control.pendulum.Pendulum()
    _, s = ref.reset_env(jax.random.PRNGKey(0), params)
    for a in (-2.0, 0.3, 1.7):
        o1, s1, r1, d1, _ = ours.step_env(None, s, jnp.array([a]), params)
        o2, s2, r2, d2, _ = ref.step_env(None, s, jnp.array([a]), params)
        np.testing.assert_allclose(o1, o2)
        np.testing.assert_allclose(r1, r2)
        s = s1

    def two_step_reward(a, env):
        _, s1, _, _, _ = env.step_env(None, s, jnp.array([a]), params)
        return env.step_env(None, s1, jnp.array([0.0]), params)[2]

    assert abs(float(jax.grad(two_step_reward)(0.5, ours))) > 1e-6
    assert float(jax.grad(two_step_reward)(0.5, ref)) == 0.0  # why gymnax's version breaks BPTT


def test_reset_cuts_the_gradient():
    """With 3-step episodes, rewards after the reset must not depend on actions before it."""
    env, params = make_pendulum()
    params = dataclasses.replace(params, max_steps_in_episode=3)
    venv = VecEnv(env, params, num_envs=2)
    obs, states = venv.reset(jax.random.PRNGKey(0))

    def rewards(actions):  # actions [6, envs, 1]
        def body(carry, xs):
            states, obs = carry
            a, k = xs
            _, obs, states, r, done, _ = venv.step(k, states, a)
            return (states, obs), r

        return jax.lax.scan(body, (states, obs), (actions, jax.random.split(jax.random.PRNGKey(1), 6)))[1]

    a0 = 0.3 * jnp.ones((6, 2, 1))
    jac = jax.jacobian(lambda a: rewards(a)[4].sum())(a0)  # reward at step 4 (second episode)
    assert np.abs(jac[:3]).max() == 0.0  # actions 0-2 belong to the first episode
    assert np.abs(jac[3]).max() > 0.0


# ── shared policy ───────────────────────────────────────────────────────────


def test_policy_starts_near_zero_and_is_bounded():
    net = Policy(4)
    p = net.init(jax.random.PRNGKey(0), jnp.zeros(64))
    x = jax.random.normal(jax.random.PRNGKey(1), (100, 64))
    a = net.apply(p, x)
    assert a.shape == (100, 4) and np.abs(a).max() < 0.2
    assert np.abs(net.apply(p, 1e3 * x)).max() <= 1.0


@pytest.fixture(scope="module")
def pend():
    env, params = make_pendulum()
    return env, params


@pytest.mark.parametrize("method", [PPO, TD3, BPTT])
def test_every_method_uses_the_same_policy_network(pend, method):
    venv = VecEnv(*pend, num_envs=8)
    agent = method(venv, 10_000)
    carry = agent.init(jax.random.PRNGKey(0))
    pp = agent.params_of(carry)
    ref = Policy(1).init(jax.random.PRNGKey(0), jnp.zeros(3))
    assert jax.tree_util.tree_structure(pp) == jax.tree_util.tree_structure(ref)
    assert agent.policy(pp)(jnp.zeros(3)).shape == (1,)


# ── PPO ─────────────────────────────────────────────────────────────────────


def test_gaussian_log_prob():
    a, m, ls = np.array([0.3, -1.2]), np.array([0.1, -1.0]), np.array([-0.5, 0.2])
    expected = norm.logpdf(a, m, np.exp(ls)).sum()
    np.testing.assert_allclose(gaussian_log_prob(a, m, ls), expected)


def test_gae_matches_a_plain_loop():
    rng = np.random.default_rng(0)
    T, N, gamma, lam = 7, 3, 0.9, 0.8
    r, v, nv = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.normal(size=(T, N))
    d = np.zeros((T, N), bool)
    d[2, 0] = d[5, 1] = True  # time-limit ends
    expected = np.zeros((T, N))
    for n in range(N):
        adv = 0.0
        for t in reversed(range(T)):
            delta = r[t, n] + gamma * nv[t, n] - v[t, n]  # always bootstrap from the true next state
            adv = delta + (0.0 if d[t, n] else gamma * lam * adv)  # but don't accumulate across the reset
            expected[t, n] = adv
    np.testing.assert_allclose(gae(r, v, nv, d, gamma, lam), expected)


def test_gae_lambda_one_is_discounted_return_minus_value():
    rng = np.random.default_rng(1)
    T, gamma = 5, 0.9
    r, v = rng.normal(size=(T, 1)), rng.normal(size=(T, 1))
    nv = np.concatenate([v[1:], [[2.0]]])  # consistent values, bootstrap 2.0 at the end
    ret = np.zeros(T)
    g = 2.0
    for t in reversed(range(T)):
        g = r[t, 0] + gamma * g
        ret[t] = g
    np.testing.assert_allclose(gae(r, v, nv, np.zeros((T, 1), bool), gamma, 1.0)[:, 0], ret - v[:, 0])


# ── TD3 ─────────────────────────────────────────────────────────────────────


def test_buffer_wraps_around():
    b = Buffer(jnp.zeros((5, 1)), jnp.zeros((5, 1)), jnp.zeros(5), jnp.zeros((5, 1)), jnp.array(0), jnp.array(0))
    for k in range(3):  # add 3 x 2 transitions to a buffer of 5
        x = jnp.array([[2.0 * k], [2.0 * k + 1]])
        b = buffer_add(b, x, x, x[:, 0], x)
    assert int(b.size) == 5 and int(b.ptr) == 1
    np.testing.assert_allclose(b.reward, [5, 1, 2, 3, 4])  # transition 5 overwrote slot 0


def test_td3_policy_and_targets_update_only_every_policy_delay(pend):
    venv = VecEnv(*pend, num_envs=8)
    agent = TD3(venv, 10_000, learning_starts=0, batch_size=8, policy_delay=2)
    carry = agent.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (64, 3))
    carry["buffer"] = buffer_add(carry["buffer"], obs, jnp.zeros((64, 1)), jnp.ones(64), obs)
    changed = lambda a, b: any(np.abs(np.asarray(x) - np.asarray(y)).max() > 0
                               for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
    c1, _ = agent.update(carry, jax.random.PRNGKey(2))  # update 0: critic + policy + targets
    assert changed(c1["critic"], carry["critic"]) and changed(c1["policy"], carry["policy"])
    assert changed(c1["critic_targ"], carry["critic_targ"])
    c2, _ = agent.update(c1, jax.random.PRNGKey(3))  # update 1: critic only
    assert changed(c2["critic"], c1["critic"])
    assert not changed(c2["policy"], c1["policy"]) and not changed(c2["policy_targ"], c1["policy_targ"])
    assert not changed(c2["critic_targ"], c1["critic_targ"])


# ── BPTT ────────────────────────────────────────────────────────────────────


def test_bptt_gradient_matches_finite_differences(pend):
    venv = VecEnv(*pend, num_envs=4)
    agent = BPTT(venv, 10_000, num_envs=4, horizon=8)
    carry = agent.init(jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(5)
    loss = lambda p: agent.per_env_loss(p, carry["states"], carry["obs"], key)[0].mean()
    direction = jax.tree_util.tree_map(lambda x: jax.random.normal(jax.random.PRNGKey(7), x.shape), carry["params"])
    shift = lambda e: jax.tree_util.tree_map(lambda p, d: p + e * d, carry["params"], direction)
    g = jax.grad(loss)(carry["params"])
    analytic = sum(float(jnp.vdot(a, b)) for a, b in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(direction)))
    eps = 1e-6
    fd = (float(loss(shift(eps))) - float(loss(shift(-eps)))) / (2 * eps)
    np.testing.assert_allclose(analytic, fd, rtol=1e-5)


def test_bptt_update_uses_the_mean_gradient_and_consistency_is_one_for_identical_envs(pend):
    venv = VecEnv(*pend, num_envs=4)
    agent = BPTT(venv, 10_000, num_envs=4, horizon=5, grad_consistency=True, grad_clip=0.0)
    carry = agent.init(jax.random.PRNGKey(0))
    same = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[:1], x.shape), (carry["states"], carry["obs"]))
    carry = {**carry, "states": same[0], "obs": same[1]}
    _, out = agent.iteration(carry, None)
    np.testing.assert_allclose(out["metrics"]["grad_cos"], 1.0, atol=1e-6)  # weights are float32
    # the gradient used equals the plain gradient of the mean loss
    k_roll = jax.random.split(carry["key"])[1]
    g = jax.grad(lambda p: agent.per_env_loss(p, carry["states"], carry["obs"], k_roll)[0].mean())(carry["params"])
    np.testing.assert_allclose(out["metrics"]["grad_norm"], np.sqrt(sum(float(jnp.vdot(x, x)) for x in jax.tree_util.tree_leaves(g))))


def test_bptt_rejects_misaligned_windows(pend):
    with pytest.raises(ValueError):
        BPTT(VecEnv(*pend, num_envs=8), 10_000, horizon=30)  # 200 is not a multiple of 30


def test_parallel_envs_start_from_distinct_flows():
    from src.env import make_env

    env = make_env("local", split="train")
    venv = VecEnv(env, env.default_params, num_envs=8)
    for seed in range(5):
        _, states = venv.reset(jax.random.PRNGKey(seed))
        flat = np.asarray(states.omega_hat).reshape(8, -1)
        assert len({row.tobytes() for row in flat}) == 8
