# Handoff: lessons from the first Kolmogorov-control project

Read this before Phase 0. Every item below cost real time to discover. Each one names the
phase of your plan it affects. Your plan is sound; these are additions and corrections, not
a replacement.

---

## 1. HydroGym 1.0.0's solver is broken. Fix it in your wrapper (affects Phase 0, everything)

Leave the library untouched and patch the env instance in `env.py`. There are three bugs:

**a) Dealiasing does nothing.** `dealiasing()` calls `.at[].set()` and throws the result
away, so the 2/3 rule is never applied. Under strong forcing the solver blows up into NaNs,
whatever the `dt`. Replace the equation's `nonlinear_terms` with a version that masks the
advection term:

```python
n, m = env.flow.grid_size
nx, ny = jnp.fft.fftfreq(n) * n, jnp.fft.rfftfreq(m) * m
mask = (jnp.abs(nx) <= n // 3)[:, None] & (ny <= m // 3)[None, :]

def nonlinear_terms(omega_hat, control_field=None):
    lap = (2j * jnp.pi) ** 2 * (kx**2 + ky**2)
    psi_hat = -omega_hat / lap.at[0, 0].set(1.0)
    u  = jnp.fft.irfftn( 2j * jnp.pi * ky * psi_hat)
    v  = jnp.fft.irfftn(-2j * jnp.pi * kx * psi_hat)
    wx = jnp.fft.irfftn( 2j * jnp.pi * kx * omega_hat)
    wy = jnp.fft.irfftn( 2j * jnp.pi * ky * omega_hat)
    adv = jnp.where(mask, jnp.fft.rfftn(-(u * wx + v * wy)), 0.0)
    return adv + eq.forcing_term() + eq.control_term(omega_hat, control_field)
```

**b) The grid isn't periodic.** The library uses `linspace(0, 2π, n)`, which repeats the
endpoint, so `sin(k y)` leaks into every Fourier mode. Use `jnp.arange(n) * 2π / n`, and set it
on `env.x/y`, `equation.real_grid` and `equation.x/y`.

**c) The control term is missing the curl factor.** `control_term` leaves out the `2πi` of
the curl that `forcing_term` applies. As a result, actions act as a force 2π times too weak
and phase-shifted by 90°. The fix:

```python
def control_term(omega_hat, control_field=None):
    if control_field is None: return jnp.zeros_like(omega_hat)
    cfx, cfy = control_field
    return 2j * jnp.pi * (kx * jnp.fft.rfftn(cfy) - ky * jnp.fft.rfftn(cfx))
```

**Also:**
- Set `jax.config.update("jax_enable_x64", True)` before anything else. The solver is
  unstable in float32 under JIT.
- The library hard-codes a 10-time-unit action window, and its rollout scans the inner loop
  twice. Write your own rollout:
  - an outer `lax.scan` over frames, each frame wrapped in `jax.checkpoint` so BPTT memory
    stays O(frames);
  - an inner scan over solver steps.
- HydroGym imports `navix`, `omegaconf` and `toml` without declaring them as dependencies.
  Install them explicitly, or the first cluster job crashes.

**Phase 0 must test the controlled flow, not just the uncontrolled one.** An uncontrolled
stability check cannot catch bug (c). Check that each forcing mode at full amplitude changes
TKE by a meaningful amount, and that nothing goes NaN at maximum forcing.

## 2. Check every agent on a known task before Phase 3

- **Use a differentiable Pendulum for BPTT.** gymnax's Pendulum applies `stop_gradient` to
  its next state, so BPTT silently gets zero gradients and collapses to zero action. Subclass
  it and rewrite `step_env` without the `stop_gradient`.
- **Pendulum targets** (Pendulum-v1, return per 200-step episode):
  - PPO ≈ −150;
  - TD3 should also solve it;
  - BPTT with horizon 20–50 ≈ −150;
  - BPTT with horizon 200 (the full episode) **fails** at ≈ −1050, with gradient norm ~3×10⁵.
    That failure is a good early demo of Q2.
- **Small PPO details decide whether PPO learns at all.** A second PPO implementation failed
  on both Pendulum and Kolmogorov until two fixes were made:
  - initial log-std set sensibly (0 on Pendulum, −0.5 on Kolmogorov);
  - each parallel env reset to its own random starting flow.
  
  Things that worked: PureJaxRL-style PPO with GAE that bootstraps through time-limit
  truncation (bootstrap from the true next observation; there are no real terminal states),
  advantage normalisation, a linear learning-rate anneal, and grad-norm clip 0.5.

## 3. Baselines depend on episode length and preset (affects Phases 1, 5, 6)

The best constant action keeps improving as episodes get longer. Best-constant TKE /
uncontrolled:

| T | 25 | 50 | 100 | 200 |
|---|---|---|---|---|
| best-constant TKE | 0.92 | 0.85 | 0.76 | 0.68 |

- Recompute the zero and best-constant baselines **for every T and every preset**.
- Optimise the constant over the full episode length, not a short window.
- Otherwise the long-T methods look better than they really are.

## 4. The reward choice changes the Q3 answer (affects the "Fixed setup")

The original project used an **L1** effort penalty:
`reward = −(mean TKE / uncontrolled TKE) − 0.1 · Σ|a_phys|`, with `a_phys = 0.5 · a` and `a ∈ [-1, 1]⁴`.

Short-horizon BPTT (H = 1, 2, 5) **collapsed to exactly zero action**. The mechanism:
- the effort cost arrives in the same step as the action;
- the TKE benefit arrives only after the flow responds, more than 1 time unit later.

With an L1 penalty the gradient at zero is nonzero, so the policy is pushed all the way to 0.
Your plan's **L2** penalty (λ·|a|²) has zero gradient at zero, so the collapse may weaken or
disappear. The L2 choice is fine as long as it's deliberate. Either:
- keep L1 so the results are comparable with the old ones, or
- run both and treat the penalty shape as part of Q3.

## 5. Plan for "nothing beats a constant action" (affects Q4; add a phase)

The main finding of the first project:
- On the local preset, almost all of the benefit comes from a constant negative push on
  forcing mode 1.
- BPTT converged to almost exactly the best constant action (an open-loop policy).
- RL beat the constant only slightly, and only at longer T:

  | T | 25 | 50 | 100 | 200 |
  |---|---|---|---|---|
  | RL margin over best constant (TKE) | 0.01 | 0.03 | 0.04 | 0.08 |

  RL also spent more effort doing it (0.6–0.7 vs 0.41).

If the observation-blanking test (Phase 4) shows that every method is open-loop, have a
follow-up ready that makes feedback necessary:
- a shorter `action_time`;
- a higher Reynolds number;
- a reward that penalises how much TKE varies rather than its mean;
- forcing that changes over time.

The nersc preset, with 10 time units per action, is expected to make feedback *harder*,
because the flow decorrelates between decisions.

## 6. BPTT experiment details (affects Phases 2 and 5)

- **What the old horizon sweep showed** (local preset, 1 time unit per step, 3 seeds, 12k
  steps):
  - H ≤ 5 collapses to zero action.
  - H = 10 works (TKE 0.87, about the best constant, reached in ~2k steps).
  - H = 25 is unstable and depends on the seed.
  - H = 50 (the full episode) fails, with gradient norm 10⁴–10⁶.
  - Clipping made no difference at any H.
  
  Your gradient-consistency measurement should test the claim that the long-H gradients
  point in random directions.
- **Plot against gradient updates as well as simulation steps.** BPTT takes
  `num_envs × H` simulation steps per update, so long H gets very few updates. Full BPTT at
  T = 200 gets about 15 updates in 24k steps.
- **Truncation windows that cross episode resets cut the lookahead.** H = 10 did badly at
  T = 25 (0.97), probably because windows straddled resets. Align windows to episode starts,
  or note this as a confound.
- **Carry env state across windows** (episodes continue, with auto-reset at the time limit).
  Make resets cut the gradient, for example with `jnp.where` on the reset.

## 7. Setup choices that were fixed and validated

| item | value |
|---|---|
| actions | 4 forcing modes, `a ∈ [-1, 1]`, physical amplitude `max_amp = 0.5` |
| observation | 8×8 average of vorticity over the action window (64 numbers), normalised |
| local preset | `dt = 5e-3` (checked against 1e-3: same transient and TKE statistics), 1 time unit per action, 10 frames per action, 50-step episodes |
| nersc preset | `dt = 1e-3`, 10 time units per action, 100-step episodes, 32 envs |
| starting flows | a bank of snapshots taken after ~100 time units of spin-up (from a perturbed `sin(x)cos(y)`), sampled every ~5 time units, split train/test with **8 test flows** |
| normalisation | `tke_ref` = mean uncontrolled TKE over the bank, so a reward of ≈ −1 per step means no control |
| discount | γ = 0.95 for PPO and TD3, an effective horizon of about 20 steps |

Old local results at T = 50 (TKE / uncontrolled, mean of 3 seeds) as a sanity target:

| controller | TKE / uncontrolled |
|---|---|
| zero action | 1.05 |
| best constant | 0.85 |
| PPO | 0.82 |
| TD3 | 0.83 |
| BPTT, H = 10 | 0.87 |

## 8. Compute (NERSC Perlmutter)

- Project account `m5401`, using shared GPU nodes (one A100 per run).
- Speed on the local preset:
  - BPTT ≈ 55 s per 1000 simulation steps;
  - PPO ≈ 15 s per 1000 simulation steps.
- An 84-run sweep took about 5 node-hours.
- Don't give the bank-building and baseline job too little time: the first one hit its 2 h
  limit.
- The user runs cluster commands themselves, because login needs MFA. Give exact
  copy-paste commands and say which machine each one runs on.

## 9. Known confound to avoid or report

The old project used a different network for each method:
- PPO: tanh, 64×64, Gaussian output with a state-independent log-std;
- TD3: ReLU, 256×256;
- BPTT: ReLU, 64×64, tanh output.

Your shared-policy rule fixes this. TD3 conventionally uses 256×256, so consider a small
check that the shared size doesn't handicap it.
