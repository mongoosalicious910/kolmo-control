"""The one policy network, shared by PPO, TD3 and BPTT, plus the critics the RL methods add.

Policy: obs -> 64 tanh -> 64 tanh -> act_dim -> tanh, so actions are in [-1, 1].
  * tanh hidden units: the PPO standard (PureJaxRL) and smooth, which suits BPTT's
    gradients through the network at every step
  * output layer initialised small (scale 0.01): every method starts from near-zero actions
  * evaluation always uses this deterministic output
How each method uses it:
  BPTT: the action is the output.
  TD3:  output + Gaussian exploration noise during training.
  PPO:  output is the mean of a Gaussian with a learned, state-independent log-std.
Critics are method machinery and never evaluated: PPO's value net V(obs), TD3's twin Q(obs, a).
"""

from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class MLP(nn.Module):
    hidden: Sequence[int]
    out: int
    activation: str = "tanh"
    out_scale: float = 1.0

    @nn.compact
    def __call__(self, x):
        act = {"tanh": nn.tanh, "relu": nn.relu}[self.activation]
        for h in self.hidden:
            x = act(nn.Dense(h, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        return nn.Dense(self.out, kernel_init=orthogonal(self.out_scale), bias_init=constant(0.0))(x)


class Policy(nn.Module):
    act_dim: int
    hidden: Sequence[int] = (64, 64)

    @nn.compact
    def __call__(self, obs):
        return jnp.tanh(MLP(tuple(self.hidden), self.act_dim, "tanh", 0.01)(obs))


class ValueNet(nn.Module):
    hidden: Sequence[int] = (64, 64)

    @nn.compact
    def __call__(self, obs):
        return MLP(tuple(self.hidden), 1, "tanh", 1.0)(obs)[..., 0]


class TwinQ(nn.Module):
    hidden: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, obs, action):
        x = jnp.concatenate([obs, action], -1)
        q1 = MLP(tuple(self.hidden), 1, "relu", 1.0)(x)[..., 0]
        q2 = MLP(tuple(self.hidden), 1, "relu", 1.0)(x)[..., 0]
        return q1, q2
