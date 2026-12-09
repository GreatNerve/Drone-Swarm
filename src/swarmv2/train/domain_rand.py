"""Per-world domain randomisation: mass +-20%, drag +-40%, motor lag 20-35 ms, mean wind 0-10 m/s (horizontal)."""
import math
from dataclasses import dataclass

import torch

from swarmv2.config import VehicleConfig


@dataclass(frozen=True)
class DomainRandConfig:
    mass_frac: float = 0.20
    drag_frac: float = 0.40
    tau_m_s: tuple = (0.020, 0.035)
    wind_mps: tuple = (0.0, 10.0)


@dataclass
class PhysParams:
    mass: torch.Tensor        # (W, 1, 1) kg
    drag_scale: torch.Tensor  # (W, 1, 1)
    tau_m: torch.Tensor       # (W, 1, 1) s
    wind_mean: torch.Tensor   # (W, 1, 3) m/s world

    def where(self, mask, other):
        """Take `other` for worlds where mask (W,) is true."""
        m = mask.view(-1, 1, 1)
        return PhysParams(*(torch.where(m, b, a) for a, b in
                            zip((self.mass, self.drag_scale, self.tau_m, self.wind_mean),
                                (other.mass, other.drag_scale, other.tau_m, other.wind_mean))))


def _u(n, lo, hi, generator, device, dtype):
    return lo + (hi - lo) * torch.rand(n, 1, 1, generator=generator, device=device, dtype=dtype)


def wind_vector(speed, heading):
    return torch.stack((speed * torch.cos(heading), speed * torch.sin(heading), torch.zeros_like(speed)), dim=-1)


def sample(n_worlds, generator, cfg=DomainRandConfig(), vehicle=VehicleConfig(), device="cpu", dtype=torch.float32):
    u = lambda lo, hi: _u(n_worlds, lo, hi, generator, device, dtype)
    speed, heading = u(*cfg.wind_mps)[..., 0], u(-math.pi, math.pi)[..., 0]
    return PhysParams(vehicle.mass_kg * u(1 - cfg.mass_frac, 1 + cfg.mass_frac),
                      u(1 - cfg.drag_frac, 1 + cfg.drag_frac), u(*cfg.tau_m_s),
                      wind_vector(speed, heading))


def nominal(n_worlds, wind_speed=0.0, heading=None, vehicle=VehicleConfig(), device="cpu", dtype=torch.float32):
    ones = torch.ones(n_worlds, 1, 1, device=device, dtype=dtype)
    heading = torch.zeros(n_worlds, 1, device=device, dtype=dtype) if heading is None else heading.view(-1, 1)
    return PhysParams(vehicle.mass_kg * ones, ones.clone(), vehicle.motor_lag_s * ones,
                      wind_vector(wind_speed * torch.ones_like(heading), heading))
