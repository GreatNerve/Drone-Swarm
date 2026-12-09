"""Branch A MLP with a Beta actor (Chou et al., ICML 2017) mapped to CTBR bounds, plus a value head."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Beta

from swarmv2.config import GRAVITY_MPS2, VehicleConfig
from swarmv2.policy.observations import EGO_DIM

RATE_MAX = (6.0, 6.0, 3.0)  # rad/s


@dataclass(frozen=True)
class EgoPolicyConfig:
    obs_dim: int = EGO_DIM
    hidden: int = 128
    layers: int = 2


def ctbr_bounds(vehicle=VehicleConfig()):
    low = torch.tensor((0.0, -RATE_MAX[0], -RATE_MAX[1], -RATE_MAX[2]))
    high = torch.tensor((4 * vehicle.max_motor_thrust_n, *RATE_MAX))
    return low, high


def _inv_softplus(y):
    return math.log(math.expm1(y))


def _mlp(i, h, layers):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.ELU()]
        d = h
    return nn.Sequential(*mods)


class EgoPolicy(nn.Module):
    def __init__(self, cfg=EgoPolicyConfig(), vehicle=VehicleConfig()):
        super().__init__()
        self.cfg = cfg
        low, high = ctbr_bounds(vehicle)
        self.register_buffer("low", low)
        self.register_buffer("high", high)
        self.actor = _mlp(cfg.obs_dim, cfg.hidden, cfg.layers)
        self.ab = nn.Linear(cfg.hidden, 8)
        self.critic = nn.Sequential(_mlp(cfg.obs_dim, cfg.hidden, cfg.layers), nn.Linear(cfg.hidden, 1))
        # Start at hover: Beta mean of thrust = m g / c_max, rates centred.
        hover = vehicle.mass_kg * GRAVITY_MPS2 / (4 * vehicle.max_motor_thrust_n)
        k = 9.0
        a0 = torch.tensor((k * hover, 4.5, 4.5, 4.5))
        b0 = torch.tensor((k * (1 - hover), 4.5, 4.5, 4.5))
        with torch.no_grad():
            self.ab.weight.mul_(0.01)
            self.ab.bias.copy_(torch.cat([(x - 1.0).apply_(_inv_softplus) for x in (a0, b0)]))

    def concentrations(self, obs):
        ab = nn.functional.softplus(self.ab(self.actor(obs))) + 1.0
        return ab[..., :4], ab[..., 4:]

    def distribution(self, obs):
        return Beta(*self.concentrations(obs))

    def to_ctbr(self, x):
        return self.low + (self.high - self.low) * x

    def from_ctbr(self, u):
        return (u - self.low) / (self.high - self.low)

    def mean_action(self, obs):
        """Differentiable deterministic CTBR (Beta mean) and its normalised value in [0, 1]."""
        a, b = self.concentrations(obs)
        x = a / (a + b)
        return self.to_ctbr(x), x

    def act(self, obs, deterministic=False):
        dist = self.distribution(obs)
        x = dist.mean if deterministic else dist.sample()
        x = x.clamp(1e-6, 1 - 1e-6)
        return self.to_ctbr(x), x, dist.log_prob(x).sum(-1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)
