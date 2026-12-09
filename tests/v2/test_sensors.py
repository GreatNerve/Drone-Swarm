"""Layer 1 sensors: heading-aligned height patch and spherical raycasts."""
import math

import numpy as np
import pytest
import torch

from swarmv2.config import SensorConfig
from swarmv2.sim import sensors
from swarmv2.sim.terrain import Terrain, make_terrain

F64 = torch.float64
SIZE = 40.0
CFG = SensorConfig()


def plane(n_worlds=1, ax=0.0, ay=0.0, c=0.0, n=21, **prims):
    axis = np.linspace(-SIZE / 2, SIZE / 2, n)
    x, y = np.meshgrid(axis, axis)
    return Terrain.from_lists(SIZE, heights=np.stack([ax * x + ay * y + c] * n_worlds), n_worlds=n_worlds,
                              dtype=F64, **prims)


def poses(n_worlds=1, n_drones=1, p=(0.0, 0.0, 2.0), yaw=0.0):
    return (torch.tensor(p, dtype=F64).expand(n_worlds, n_drones, 3).clone(),
            torch.full((n_worlds, n_drones), yaw, dtype=F64))


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, 0.7, -2.0])
def test_patch_matches_analytic_plane_and_tilted_plane(yaw):
    ax, ay, c = 0.2, -0.1, 0.5
    terrain = plane(ax=ax, ay=ay, c=c)
    pos, yaws = poses(p=(1.0, -2.0, 3.0), yaw=yaw)
    patch = sensors.height_patch(terrain, pos, yaws, CFG)
    off = (np.arange(9) - 4.0)
    for i in range(9):
        for j in range(9):
            x = 1.0 + off[i] * math.cos(yaw) - off[j] * math.sin(yaw)
            y = -2.0 + off[i] * math.sin(yaw) + off[j] * math.cos(yaw)
            assert patch[0, 0, i, j].item() == pytest.approx(ax * x + ay * y + c - 3.0, abs=1e-9)
    flat = sensors.height_patch(plane(c=1.0), pos, yaws, CFG)
    assert torch.allclose(flat, torch.full_like(flat, -2.0))


def test_patch_rotates_with_heading():
    terrain = plane(ax=1.0)  # height equals x
    north = sensors.height_patch(terrain, *poses(yaw=math.pi / 2), CFG)[0, 0]
    east = sensors.height_patch(terrain, *poses(yaw=0.0), CFG)[0, 0]
    assert torch.allclose(east, east[:, :1].expand(9, 9) + 0 * east) and east[8, 4] - east[0, 4] == pytest.approx(8.0)
    assert torch.allclose(north, north[:1, :].expand(9, 9)) and north[4, 0] - north[4, 8] == pytest.approx(8.0)
    custom = SensorConfig(patch_size=5, patch_spacing_m=0.5)
    assert sensors.height_patch(terrain, *poses(), custom).shape == (1, 1, 5, 5)


def test_yaw_from_quat():
    yaw = torch.tensor([0.3, -2.5, 3.0], dtype=F64)
    q = torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)
    assert torch.allclose(sensors.yaw_from_quat(q), yaw)


def test_rays_match_analytic_flat_ground():
    pos, yaw = poses(p=(0.0, 0.0, 2.0))
    out = sensors.raycast(plane(), pos, yaw, CFG)[0, 0]
    assert out.shape == (CFG.rays_v, CFG.rays_h)
    elevation = np.radians(np.linspace(*CFG.vertical_fov_deg, CFG.rays_v))
    for k, e in enumerate(elevation):
        expected = min(1.0, 2.0 / -math.sin(e) / CFG.max_range_m) if e < 0 else 1.0
        assert torch.allclose(out[k], torch.full_like(out[k], expected), atol=1e-9)


def test_rays_are_heading_aligned_and_hit_a_sphere():
    terrain = plane(c=-50.0, spheres=[[(0, 5, 2, 1.0, 0, 0, 0, 0)]])
    mid = CFG.rays_v // 2
    out = sensors.raycast(terrain, *poses(yaw=math.pi / 2), CFG)[0, 0, mid]
    assert out[0].item() == pytest.approx(0.4, abs=1e-9)
    assert (out[1:] == 1.0).all()
    out = sensors.raycast(terrain, *poses(yaw=0.0), CFG)[0, 0, mid]
    assert out[CFG.rays_h // 4].item() == pytest.approx(0.4, abs=1e-9) and out[0].item() == 1.0


def test_noise_and_dropout_hooks_are_off_by_default_and_seedable():
    terrain = plane(c=-50.0, spheres=[[(0, 5, 2, 1.0, 0, 0, 0, 0)]])
    pos, yaw = poses()
    base = sensors.raycast(terrain, pos, yaw, CFG)
    assert torch.equal(base, sensors.raycast(terrain, pos, yaw, CFG))
    assert torch.equal(sensors.raycast(terrain, pos, yaw, SensorConfig(ray_dropout_prob=1.0)), torch.ones_like(base))
    noisy = SensorConfig(ray_noise_std=0.05, patch_noise_std_m=0.1)
    first = sensors.raycast(terrain, pos, yaw, noisy, torch.Generator().manual_seed(1))
    again = sensors.raycast(terrain, pos, yaw, noisy, torch.Generator().manual_seed(1))
    assert torch.equal(first, again) and not torch.equal(first, base)
    assert first.min() >= 0 and first.max() <= 1
    clean = sensors.height_patch(terrain, pos, yaw, CFG)
    assert not torch.equal(sensors.height_patch(terrain, pos, yaw, noisy, torch.Generator().manual_seed(1)), clean)


def test_shapes_at_four_worlds_eight_drones():
    terrain = make_terrain("mixed", [0, 1, 2, 3])
    pos = torch.zeros(4, 8, 3)
    pos[..., 2] = 3.0
    yaw = torch.linspace(0, 3, 8).expand(4, 8)
    assert sensors.height_patch(terrain, pos, yaw, CFG).shape == (4, 8, 9, 9)
    rays = sensors.raycast(terrain, pos, yaw, CFG)
    assert rays.shape == (4, 8, 5, 16) and rays.min() >= 0 and rays.max() <= 1
    assert torch.isfinite(rays).all()
