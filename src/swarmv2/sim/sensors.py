"""Batched egocentric sensors: a heading-aligned height patch and spherical raycasts (positions (W,D,3), yaw (W,D))."""
import math

import torch

from swarmv2.config import SensorConfig


def yaw_from_quat(q):
    """Heading (rotation about world z) of unit quaternions [w, x, y, z]."""
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _noisy(x, std, generator):
    return x + std * torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)


def height_patch(terrain, pos, yaw, cfg=SensorConfig(), generator=None):
    """(W,D,n,n) ground height minus drone altitude. patch[..., i, j] is at forward offset (i - c) * spacing and
    left offset (j - c) * spacing, c = (n - 1) / 2, where forward = (cos yaw, sin yaw)."""
    n = cfg.patch_size
    off = (torch.arange(n, device=pos.device, dtype=pos.dtype) - (n - 1) / 2) * cfg.patch_spacing_m
    fwd, left = off[:, None], off[None, :]
    c, s = torch.cos(yaw)[..., None, None], torch.sin(yaw)[..., None, None]
    x = pos[..., 0, None, None] + fwd * c - left * s
    y = pos[..., 1, None, None] + fwd * s + left * c
    patch = terrain.height(torch.stack((x, y), -1)) - pos[..., 2, None, None]
    return _noisy(patch, cfg.patch_noise_std_m, generator) if cfg.patch_noise_std_m > 0 else patch


def ray_directions(yaw, cfg=SensorConfig()):
    """Unit directions (W,D,rays_v,rays_h,3): azimuth 2 pi j / rays_h from the heading, elevation spanning the fov."""
    lo, hi = (math.radians(a) for a in cfg.vertical_fov_deg)
    k = torch.arange(cfg.rays_v, device=yaw.device, dtype=yaw.dtype)
    if cfg.rays_v > 1:
        elevation = lo + (hi - lo) * k / (cfg.rays_v - 1)
    else:
        elevation = torch.full_like(k, (lo + hi) / 2)
    j = torch.arange(cfg.rays_h, device=yaw.device, dtype=yaw.dtype)
    azimuth = yaw[..., None, None] + 2 * math.pi * j / cfg.rays_h
    el, azimuth = torch.broadcast_tensors(elevation[:, None], azimuth)
    return torch.stack((torch.cos(el) * torch.cos(azimuth), torch.cos(el) * torch.sin(azimuth), torch.sin(el)), -1)


def raycast(terrain, pos, yaw, cfg=SensorConfig(), generator=None):
    """(W,D,rays_v,rays_h) clearance along each ray divided by max_range (1 means nothing within range)."""
    dirs = ray_directions(yaw, cfg)
    n_w, n_d = pos.shape[:2]
    t = terrain.raycast(pos, dirs.reshape(n_w, n_d, -1, 3), cfg.max_range_m, cfg.ground_march_step_m)
    out = (t / cfg.max_range_m).reshape(dirs.shape[:-1])
    if cfg.ray_noise_std > 0:
        out = _noisy(out, cfg.ray_noise_std, generator).clamp(0.0, 1.0)
    if cfg.ray_dropout_prob > 0:
        drop = torch.rand(out.shape, generator=generator, device=out.device) < cfg.ray_dropout_prob
        out = torch.where(drop, torch.ones_like(out), out)
    return out
