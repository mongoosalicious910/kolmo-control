"""Phase 0: is the patched simulator correct, controllable and differentiable?

Run: .venv/bin/python -m pytest tests/test_env.py -v      (needs data/local/ic_bank.npz: python -m src.bank)
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.env import make_env, rollout_policy


@pytest.fixture(scope="module")
def env():
    return make_env("local", split="test")


@pytest.fixture(scope="module")
def raw_env():
    return make_env("local", bank=False)


# ── solver patches (HANDOFF.md section 1) ───────────────────────────────────


def test_grid_is_periodic(raw_env):
    y = np.asarray(raw_env.y[0])
    assert np.allclose(np.diff(y), 2 * np.pi / raw_env.m)
    assert y[-1] < 2 * np.pi - 1e-9  # endpoint not repeated
    assert raw_env.equation.real_grid[1] is raw_env.y or np.allclose(raw_env.equation.real_grid[1], raw_env.y)


def test_base_forcing_is_a_single_fourier_mode(raw_env):
    """With a periodic grid, sin(4y) must live in exactly one Fourier mode (no leakage)."""
    f = np.abs(np.asarray(raw_env.equation.forcing_term()))
    big = f > 1e-8 * f.max()
    assert big.sum() == 1


def test_dealiasing_removes_high_modes(env):
    w = env.ic_bank[0]
    nonlin = np.asarray(env.equation.nonlinear_terms(w, None) - env.equation.forcing_term())
    mask = np.asarray(env._dealias_mask)
    assert np.abs(nonlin[~mask]).max() == 0.0
    assert np.abs(nonlin[mask]).max() > 0.0


def test_control_on_mode1_equals_scaled_base_forcing(env):
    """Mode 1 is sin(4y), the same shape as the base forcing sin(4y). With the curl fixed,
    a control field of amplitude A must contribute exactly A times the base forcing term
    (the library's version is 2*pi too small and 90 degrees out of phase)."""
    A = 0.3
    cf = env._control_field(jnp.array([A, 0.0, 0.0, 0.0]), env.default_params)
    ctrl = np.asarray(env.equation.control_term(None, cf))
    base = np.asarray(env.equation.forcing_term())
    np.testing.assert_allclose(ctrl, A * base, atol=1e-10 * np.abs(base).max())


# ── behaviour of the flow ───────────────────────────────────────────────────


def test_deterministic(env):
    const = lambda o, k: jnp.array([-0.5, 0.2, 0.0, 0.1])
    run = jax.jit(lambda w: rollout_policy(env, const, w, num_steps=3)[0]["tke"])
    a, b = run(env.ic_bank[0]), run(env.ic_bank[0])
    assert np.array_equal(a, b)


def test_bank_is_turbulent(env):
    """Test snapshots are different from each other and have TKE near the reference."""
    tke = np.array([float(env.tke(w)) for w in env.ic_bank]) / env.default_params.tke_ref
    assert 0.6 < tke.mean() < 1.4
    assert np.std(tke) > 0.01


@pytest.fixture(scope="module")
def actuation_response(env):
    """Mean normalised TKE over 20 steps from 3 test ICs, for zero and each mode at +-1."""
    acts = np.concatenate([np.zeros((1, 4)), np.eye(4), -np.eye(4)])

    @jax.jit
    def run(a):
        policy = lambda o, k: a
        out = jax.vmap(lambda w: rollout_policy(env, policy, w, num_steps=20)[0])(env.ic_bank[:3])
        return out["tke"].mean(), jnp.isfinite(out["tke"]).all()

    res = [run(jnp.asarray(a)) for a in acts]
    names = ["zero"] + [f"+a{i + 1}" for i in range(4)] + [f"-a{i + 1}" for i in range(4)]
    return {n: (float(t), bool(f)) for n, (t, f) in zip(names, res)}


def test_controlled_flow_is_finite(actuation_response):
    assert all(finite for _, finite in actuation_response.values())


def test_every_mode_changes_tke(actuation_response):
    print("\nactuation response (TKE / tke_ref):", {k: round(v[0], 3) for k, v in actuation_response.items()})
    zero = actuation_response["zero"][0]
    for name, (tke, _) in actuation_response.items():
        if name != "zero":
            assert abs(tke - zero) > 2e-3, f"{name} has no measurable effect"
    # mode 1 scales the driving force itself: pushing against it must clearly lower TKE
    assert actuation_response["-a1"][0] < zero - 0.1
    assert actuation_response["+a1"][0] > zero + 0.1


def test_max_forcing_is_finite_over_an_episode(env):
    for a in (jnp.ones(4), -jnp.ones(4)):
        out, w = jax.jit(lambda w: rollout_policy(env, lambda o, k: a, w))(env.ic_bank[0])
        assert np.isfinite(np.asarray(out["tke"])).all() and np.isfinite(np.asarray(w)).all()


# ── gradients (what BPTT relies on) ─────────────────────────────────────────


@pytest.mark.parametrize("num_steps", [1, 3])
def test_gradient_matches_finite_differences(env, num_steps):
    """d(sum of rewards)/d(constant action) through the solver vs central differences."""
    w0 = env.ic_bank[1]

    def total_reward(a):
        return rollout_policy(env, lambda o, k: a, w0, num_steps=num_steps)[0]["reward"].sum()

    f = jax.jit(total_reward)
    a0 = jnp.array([-0.3, 0.2, -0.1, 0.15])  # away from 0 so the L1 penalty is differentiable
    g = np.asarray(jax.jit(jax.grad(total_reward))(a0))
    eps = 1e-5
    fd = np.array([(float(f(a0 + eps * e)) - float(f(a0 - eps * e))) / (2 * eps) for e in np.eye(4)])
    print(f"\n{num_steps} step(s): autodiff {np.round(g, 6)}  finite-diff {np.round(fd, 6)}")
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-6)


def test_gradient_wrt_initial_state_is_finite(env):
    """Gradient flows through the state, not only through the action (needed for multi-step BPTT)."""
    a = jnp.array([-0.3, 0.0, 0.0, 0.0])
    w0, dw = env.ic_bank[2], env.ic_bank[3] - env.ic_bank[2]

    def f(s):  # reward along the line from IC 2 towards IC 3
        return rollout_policy(env, lambda o, k: a, w0 + s * dw, num_steps=2)[0]["reward"].sum()

    g = float(jax.jit(jax.grad(f))(0.0))
    eps = 1e-6
    fd = (float(jax.jit(f)(eps)) - float(jax.jit(f)(-eps))) / (2 * eps)
    print(f"\nstate gradient: autodiff {g:.6f}  finite-diff {fd:.6f}")
    assert np.isfinite(g) and abs(g) > 0
    np.testing.assert_allclose(g, fd, rtol=1e-3)
