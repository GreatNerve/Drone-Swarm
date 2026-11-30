"""Sliding-window wind estimator (Neural-Fly style): attitude, thrust and velocity residuals -> body-frame wind."""
from dataclasses import dataclass

import torch
from torch import nn

from swarmv2.config import GRAVITY_MPS2, SimConfig, VehicleConfig
from swarmv2.sim.physics import quat_to_matrix

FEATURES = 10  # projected gravity 3, collective thrust 1, body velocity 3, body acceleration residual 3


@dataclass(frozen=True)
class WindEstimatorConfig:
    window: int = 20
    hidden: int = 64
    kind: str = "mlp"  # mlp | gru


def step_features(q, v, v_prev, c_cmd, vehicle=VehicleConfig(), sim=SimConfig()):
    """(..., 10) per-step features. The residual is the measured acceleration minus the nominal thrust-plus-gravity
    model, so it carries drag (and therefore wind) information."""
    rot = quat_to_matrix(q)
    rot_t = rot.transpose(-1, -2)
    g = v.new_tensor((0.0, 0.0, -GRAVITY_MPS2))
    accel = (v - v_prev) * sim.control_hz
    model = rot[..., :, 2] * (c_cmd.unsqueeze(-1) / vehicle.mass_kg) + g
    body = lambda x: (rot_t @ x.unsqueeze(-1)).squeeze(-1)
    hover = vehicle.mass_kg * GRAVITY_MPS2
    return torch.cat((body(v.new_tensor((0.0, 0.0, -1.0)).expand_as(v)), (c_cmd / hover).unsqueeze(-1),
                      body(v) / 5.0, body(accel - model) / 5.0), dim=-1)


class WindHistory:
    """Rolling (W, D, window, FEATURES) buffer; pushes are out of the autograd graph."""

    def __init__(self, shape, window, device="cpu", dtype=torch.float32):
        self.buffer = torch.zeros(*shape, window, FEATURES, device=device, dtype=dtype)

    def push(self, features):
        self.buffer = torch.cat((self.buffer[..., 1:, :], features.detach().unsqueeze(-2)), dim=-2)
        return self.buffer

    def reset(self, mask):
        self.buffer = torch.where(mask[..., None, None], torch.zeros_like(self.buffer), self.buffer)


class WindEstimator(nn.Module):
    def __init__(self, cfg=WindEstimatorConfig()):
        super().__init__()
        self.cfg = cfg
        if cfg.kind == "gru":
            self.gru = nn.GRU(FEATURES, cfg.hidden, batch_first=True)
            self.head = nn.Linear(cfg.hidden, 3)
        elif cfg.kind == "mlp":
            self.mlp = nn.Sequential(nn.Linear(cfg.window * FEATURES, cfg.hidden), nn.ELU(),
                                     nn.Linear(cfg.hidden, cfg.hidden), nn.ELU(), nn.Linear(cfg.hidden, 3))
        else:
            raise ValueError("kind must be mlp or gru")

    def forward(self, window):
        """window (..., L, FEATURES) -> body-frame wind estimate (..., 3), m/s."""
        lead = window.shape[:-2]
        flat = window.reshape(-1, *window.shape[-2:])
        if self.cfg.kind == "gru":
            out = self.head(self.gru(flat)[0][:, -1])
        else:
            out = self.mlp(flat.flatten(1))
        return 5.0 * out.reshape(*lead, 3)


def true_body_wind(q, wind_world):
    return (quat_to_matrix(q).transpose(-1, -2) @ wind_world.unsqueeze(-1)).squeeze(-1)


def supervised_loss(estimate, q, wind_world):
    return nn.functional.mse_loss(estimate, true_body_wind(q, wind_world).detach())
