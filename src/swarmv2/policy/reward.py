"""Mode-conditioned smooth reward r = w_track r_track + w_form r_form + w_stab(alpha) r_stab + w_obs r_obs + w_act r_act."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RewardConfig:
    w_track: float = 1.0
    w_form: float = 0.5
    w_stab_steady: float = 1.0   # alpha = 0
    w_stab_agile: float = 0.1    # alpha = 1
    w_obs: float = 2.0
    w_act: float = 0.1
    c1: float = 0.01
    c2: float = 10.0
    c3: float = 0.5
    theta_max_steady_rad: float = math.radians(10.0)
    theta_max_agile_rad: float = math.radians(45.0)
    d_risk_m: float = 1.0
    huber_beta: float = 1.0
    track_clip_m: float = 3.0


def w_stab(alpha, cfg=RewardConfig()):
    return cfg.w_stab_agile + (cfg.w_stab_steady - cfg.w_stab_agile) * (1.0 - alpha)


def theta_max(alpha, cfg=RewardConfig()):
    return cfg.theta_max_steady_rad + (cfg.theta_max_agile_rad - cfg.theta_max_steady_rad) * alpha


def _huber(x, beta):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=beta).sum(-1)


def _clip_norm(x, limit):
    return x * torch.clamp(limit / x.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)


def reward(alpha, track_error, velocity, v_target, form_error, formation_weight, omega, accel, tilt,
           agl_error, d_min, n_obs, u, u_prev, cfg=RewardConfig()):
    """Per-drone reward (...) and its terms. Shapes: vectors (..., 3), scalars (...).

    track_error: target - p; v_target: desired velocity; form_error: slot - p; tilt: rad;
    agl_error: AGL - target AGL; d_min: measured clearance; n_obs: unit vector toward that surface;
    u, u_prev: normalised CTBR actions.
    """
    r_track = -(_huber(_clip_norm(track_error, cfg.track_clip_m), cfg.huber_beta)
                + _huber(velocity - v_target, cfg.huber_beta))
    r_form = -formation_weight * _huber(form_error, cfg.huber_beta)
    r_stab = -((omega ** 2).sum(-1) + cfg.c1 * (accel ** 2).sum(-1)
               + cfg.c2 * torch.clamp(tilt - theta_max(alpha, cfg), min=0.0) ** 2 + cfg.c3 * agl_error ** 2)
    closing = torch.clamp((velocity * n_obs).sum(-1), min=0.0).detach()
    r_obs = -torch.clamp(cfg.d_risk_m - d_min, min=0.0) ** 2 * (1.0 + closing)
    r_act = -((u - u_prev) ** 2).sum(-1)
    terms = {"track": r_track, "form": r_form, "stab": r_stab, "obs": r_obs, "act": r_act}
    total = (cfg.w_track * r_track + cfg.w_form * r_form + w_stab(alpha, cfg) * r_stab
             + cfg.w_obs * r_obs + cfg.w_act * r_act)
    return total, terms
