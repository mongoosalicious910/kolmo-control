"""The one environment wrapper: HydroGym's Kolmogorov flow with a patched solver.

Every method (PPO, TD3, BPTT, baselines) goes through `make_env`, so all of them see the
same flow, actions, observations and reward.

Patches applied to the env *instance* (the installed library is left untouched); see
HANDOFF.md section 1:
  a) 2/3 dealiasing that actually happens (the library discards its `.at[].set()` result)
  b) periodic grid `arange(n) * 2pi / n` (the library's linspace repeats the endpoint)
  c) control term with the curl factor 2*pi*i that `forcing_term` applies but `control_term` omits
plus our own rollout: outer scan over frames (each `jax.checkpoint`ed, so BPTT memory is
O(frames)), inner scan over solver steps.

Physics (library defaults): 64x64 grid, Re = 200, base forcing sin(4y) in x.
Actions: a in [-1, 1]^4, physical amplitude max_amp * a on modes sin(k y), k = 4, 5, 6, 7.
Note that mode 1 (k = 4) is the same shape as the base forcing, so a1 < 0 directly weakens
the force that drives the flow.
Observation: velocity magnitude |u| at 8x8 evenly spaced grid points, averaged over the
frames of the last action window, divided by `obs_scale`.
Reward per step: -(mean TKE over the window / tke_ref) - penalty * effort, where
effort = sum |a_phys| (L1) or sum a_phys^2 (L2). Reward ~ -1 means "no better than uncontrolled".
"""

import dataclasses
import os
from typing import Optional

import jax

jax.config.update("jax_enable_x64", True)  # the solver is unstable in float32 under JIT

import chex
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax

from hydrogym.jax.envs.kolmogorov import KolmogorovFlow, KolmogorovFlowParams, KolmogorovFlowState
from hydrogym.jax.utils.utils import compute_tke

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# "local": sized for a laptop CPU (dt = 5e-3 was checked against 1e-3 in the first project:
# same transient and TKE statistics). "nersc": HydroGym's own dt and 10-time-unit action window.
PRESETS = {
    "local": dict(dt=5e-3, action_time=1.0, frames_per_action=10, max_episode_steps=50),
    "nersc": dict(dt=1e-3, action_time=10.0, frames_per_action=10, max_episode_steps=100),
}
PENALTY_TYPES = ("l1", "l2")


@struct.dataclass
class KolmoParams(KolmogorovFlowParams):
    tke_ref: float = 1.0  # mean uncontrolled TKE over the IC bank
    obs_scale: float = 1.0  # observations are divided by this
    max_amp: float = 0.5  # physical forcing amplitude for |a| = 1
    penalty: float = 0.1  # lambda in the reward
    penalty_type: str = struct.field(pytree_node=False, default="l1")


class KolmoEnv(KolmogorovFlow):
    def __init__(
        self,
        dt: float = 5e-3,
        action_time: float = 1.0,
        frames_per_action: int = 10,
        max_episode_steps: int = 50,
        penalty: float = 0.1,
        penalty_type: str = "l1",
        max_amp: float = 0.5,
        ic_bank: Optional[np.ndarray] = None,
        tke_ref: float = 1.0,
        obs_scale: float = 1.0,
    ):
        if penalty_type not in PENALTY_TYPES:
            raise ValueError(f"penalty_type must be one of {PENALTY_TYPES}")
        super().__init__(env_config={"dt": dt}, flow_config={})
        self.integrator.dt = dt  # the parent builds the integrator before our params exist
        self._patch_solver()

        steps = action_time / dt / frames_per_action
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError("action_time / dt must be a multiple of frames_per_action")
        self.frames_per_action = int(frames_per_action)
        self.steps_per_frame = int(round(steps))
        self._params = KolmoParams(
            action_dim=4,
            obs_dim=self.flow.obs_size**2,
            min_action=-1.0,
            max_action=1.0,
            dt=dt,
            action_time=action_time,
            max_episode_steps=max_episode_steps,
            reward_alpha=1.0,
            tke_ref=tke_ref,
            obs_scale=obs_scale,
            max_amp=max_amp,
            penalty=penalty,
            penalty_type=penalty_type,
        )
        self.ic_bank = None if ic_bank is None else jnp.asarray(ic_bank)

    # ── solver patches ──────────────────────────────────────────────────────

    def _patch_solver(self):
        n, m = self.flow.grid_size
        grid = jnp.meshgrid(jnp.arange(n) * 2 * jnp.pi / n, jnp.arange(m) * 2 * jnp.pi / m, indexing="ij")
        self.x, self.y = grid  # used by _control_field
        self.equation.real_grid = grid  # used by forcing_term
        self.equation.x, self.equation.y = grid
        nx, ny = jnp.fft.fftfreq(n) * n, jnp.fft.rfftfreq(m) * m
        self._dealias_mask = (jnp.abs(nx) <= n // 3)[:, None] & (ny <= m // 3)[None, :]
        self.equation.control_term = self._curl_control_term
        self.equation.nonlinear_terms = self._dealiased_nonlinear_terms

    def _curl_control_term(self, omega_hat, control_field=None):
        if control_field is None:
            return jnp.zeros_like(omega_hat)
        cfx, cfy = control_field
        return 2j * jnp.pi * (self.kx * jnp.fft.rfftn(cfy) - self.ky * jnp.fft.rfftn(cfx))

    def _dealiased_nonlinear_terms(self, omega_hat, control_field=None):
        eq = self.equation
        lap = (2j * jnp.pi) ** 2 * (self.kx**2 + self.ky**2)
        psi_hat = -omega_hat / lap.at[0, 0].set(1.0)
        u = jnp.fft.irfftn(2j * jnp.pi * self.ky * psi_hat)
        v = jnp.fft.irfftn(-2j * jnp.pi * self.kx * psi_hat)
        wx = jnp.fft.irfftn(2j * jnp.pi * self.kx * omega_hat)
        wy = jnp.fft.irfftn(2j * jnp.pi * self.ky * omega_hat)
        adv = jnp.where(self._dealias_mask, jnp.fft.rfftn(-(u * wx + v * wy)), 0.0)
        return adv + eq.forcing_term() + eq.control_term(omega_hat, control_field)

    # ── dynamics ────────────────────────────────────────────────────────────

    def _rollout(self, omega_hat0, params=None, control_field=None):
        """Advance one action window. Returns (final state, `frames_per_action` evenly spaced frames)."""
        step_fn = self.integrator.RK4_CN(control_field=control_field)

        def inner(w, _):
            return step_fn(w), None

        @jax.checkpoint  # only matters under differentiation: store frames, not every solver step
        def outer(w, _):
            w, _ = lax.scan(inner, w, None, length=self.steps_per_frame)
            return w, w

        return lax.scan(outer, omega_hat0, None, length=self.frames_per_action)

    def tke(self, omega_hat):
        return compute_tke(omega_hat, self.kx, self.ky, self.n)

    def physical_action(self, action, params):
        return jnp.clip(action, -1.0, 1.0) * params.max_amp

    @staticmethod
    def effort(a_phys, params):
        return jnp.sum(jnp.abs(a_phys)) if params.penalty_type == "l1" else jnp.sum(a_phys**2)

    # ── gymnax interface ────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "KolmoEnv"

    @property
    def default_params(self) -> KolmoParams:
        return getattr(self, "_params", None) or KolmoParams(action_dim=4, obs_dim=64)

    def get_obs(self, state, params, key=None):
        return self._trajectory_mean_obs(state.trajectory) / params.obs_scale

    def _state_from(self, omega0):
        trajectory = jnp.repeat(omega0[None], self.frames_per_action, axis=0)
        return KolmogorovFlowState(trajectory=trajectory, omega_hat=omega0, time=jnp.array(0), terminal=jnp.array(False))

    def reset_env(self, key: chex.PRNGKey, params: KolmoParams):
        if self.ic_bank is None:
            omega0 = self.flow.initialize_state()
        else:
            omega0 = self.ic_bank[jax.random.randint(key, (), 0, self.ic_bank.shape[0])]
        state = self._state_from(omega0)
        return self.get_obs(state, params), state

    def reset_to(self, omega0, params=None):
        """Deterministic reset to a given vorticity field (evaluation, baselines)."""
        params = params or self.default_params
        state = self._state_from(omega0)
        return self.get_obs(state, params), state

    def step_env(self, key, state, action, params: KolmoParams):
        a_phys = self.physical_action(action, params)
        final_w, trajectory = self._rollout(state.omega_hat, params, self._control_field(a_phys, params))
        tke = jnp.mean(jax.vmap(self.tke)(trajectory)) / params.tke_ref
        effort = self.effort(a_phys, params)
        reward = -(tke + params.penalty * effort)
        next_state = KolmogorovFlowState(trajectory=trajectory, omega_hat=final_w, time=state.time + 1, terminal=jnp.array(False))
        done = self.is_terminal(next_state, params)
        info = {"tke": tke, "effort": effort, "discount": self.discount(next_state, params)}
        return self.get_obs(next_state, params), next_state, reward, done, info


# ── construction ────────────────────────────────────────────────────────────


def bank_path(preset: str) -> str:
    return os.path.join(ROOT, "data", preset, "ic_bank.npz")


def make_env(preset: str = "local", split: str = "train", bank: bool = True, **overrides) -> KolmoEnv:
    """The env for `preset`, with resets drawn from the `split` ("train" / "test") part of its IC bank.

    `overrides` replace preset settings or reward settings (e.g. max_episode_steps=100, penalty_type="l2").
    With bank=False there is no bank and tke_ref = obs_scale = 1 (only for building the bank).
    """
    kwargs = {**PRESETS[preset], **overrides}
    if bank:
        d = np.load(bank_path(preset))
        kwargs.update(ic_bank=d[split], tke_ref=float(d["tke_ref"]), obs_scale=float(d["obs_scale"]))
    return KolmoEnv(**kwargs)


def rollout_policy(env, policy_fn, omega0, key=None, num_steps=None, params=None):
    """Run `policy_fn(obs, key) -> action` from vorticity field `omega0`. jit/vmap/grad friendly.

    Returns a per-step dict (reward, tke, effort, action, obs) and the final vorticity field.
    """
    params = params or env.default_params
    num_steps = num_steps or params.max_episode_steps
    obs, state = env.reset_to(omega0, params)
    keys = jax.random.split(jax.random.PRNGKey(0) if key is None else key, num_steps)

    def body(carry, key):
        obs, state = carry
        action = policy_fn(obs, key)
        next_obs, state, reward, _, info = env.step_env(None, state, action, params)
        out = {"reward": reward, "tke": info["tke"], "effort": info["effort"], "action": jnp.clip(action, -1, 1), "obs": obs}
        return (next_obs, state), out

    (_, state), out = lax.scan(body, (obs, state), keys)
    return out, state.omega_hat


def with_params(env: KolmoEnv, **changes) -> KolmoParams:
    """A copy of env.default_params with `changes` (e.g. max_episode_steps)."""
    return dataclasses.replace(env.default_params, **changes)
