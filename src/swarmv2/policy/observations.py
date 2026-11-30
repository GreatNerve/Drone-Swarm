"""Branch A ego features and the Layer 3 conditioning vector."""
import torch

from swarmv2.sim.physics import quat_to_matrix

V_STEADY_MPS = 1.5
V_AGILE_MPS = 6.0
OFFSET_CLIP_M = 5.0
INTEGRAL_CLIP = 2.0
COND_DIM = 4
EGO_DIM = 3 + 3 + 3 + 3 + 3 + 3 + COND_DIM


def cruise_speed_cap(alpha):
    """Explicit cap: linear in alpha from V_STEADY to V_AGILE (ratio 4)."""
    return V_STEADY_MPS + (V_AGILE_MPS - V_STEADY_MPS) * alpha


def conditioning(alpha, target_agl, formation_weight):
    """[agility_alpha, cruise_speed_cap, target_agl, formation_weight] (..., 4), cap and AGL normalised."""
    return torch.stack((alpha, cruise_speed_cap(alpha) / V_AGILE_MPS, target_agl / 5.0, formation_weight), dim=-1)


def update_integral(integral, slot_error_world, alpha, dt):
    """Integral of slot error, active only in STEADY (scaled by 1 - alpha), clipped against wind-up."""
    gain = (1.0 - alpha).unsqueeze(-1)
    return torch.clamp(integral + gain * slot_error_world * dt, -INTEGRAL_CLIP, INTEGRAL_CLIP)


def ego_features(q, v, omega, slot_error_world, integral_world, wind_body, cond):
    """(..., EGO_DIM). slot_error_world = slot - p."""
    rot_t = quat_to_matrix(q).transpose(-1, -2)
    body = lambda x: (rot_t @ x.unsqueeze(-1)).squeeze(-1)
    norm = slot_error_world.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    offset = slot_error_world * torch.clamp(OFFSET_CLIP_M / norm, max=1.0)
    gravity = body(torch.tensor((0.0, 0.0, -1.0), dtype=v.dtype, device=v.device).expand_as(v))
    return torch.cat((body(v) / 5.0, gravity, omega / 5.0, body(offset) / OFFSET_CLIP_M,
                      body(integral_world) / INTEGRAL_CLIP, wind_body / 10.0, cond), dim=-1)
