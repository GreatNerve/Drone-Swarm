import numpy as np
import pytest

from swarmv2.sim.sensors import height_patch, spherical_ray_directions, spherical_range_sensor
from swarmv2.sim.terrain import make_terrain


def test_height_patch_shape_and_heading_rotation():
    terrain = make_terrain("rolling", seed=1000)
    positions = np.array([[[0.0, 0.0, 8.0]]])
    quaternions = np.array([[[1.0, 0.0, 0.0, 0.0]]])
    patch = height_patch(terrain, positions, quaternions)
    assert patch.shape == (1, 1, 1, 9, 9)
    assert patch[0, 0, 0, 4, 4] == pytest.approx(terrain.sample(0.0, 0.0), abs=1e-9)
    yawed = quaternions.copy()
    yawed[..., 3] = np.sin(np.pi / 4)
    yawed[..., 0] = np.cos(np.pi / 4)
    rotated = height_patch(terrain, positions, yawed)
    # At +90 degrees yaw, local (x, y) samples world (-y, x).
    np.testing.assert_allclose(rotated[0, 0, 0], np.rot90(patch[0, 0, 0]), atol=1e-9)


def test_spherical_sensor_has_16_by_5_rays_and_hits_ground():
    terrain = make_terrain("rolling", seed=1000)
    positions = np.array([[[0.0, 0.0, 5.0]]])
    distances = spherical_range_sensor(terrain, positions, max_distance=20.0)
    assert distances.shape == (1, 1, 80)
    assert len(spherical_ray_directions()) == 80
    ground = terrain.sample(0.0, 0.0)
    assert np.min(distances) == pytest.approx(5.0 - ground - 0.18, abs=0.5)


def test_analytic_downward_ray_matches_heightfield_distance():
    terrain = make_terrain("rolling", seed=1000)
    height = float(terrain.sample(2.0, -3.0))
    positions = np.array([[[2.0, -3.0, height + 5.0]]])
    down = np.array([[0.0, 0.0, -1.0]])
    distance = spherical_range_sensor(terrain, positions, directions=down, max_distance=20.0)
    assert distance[0, 0, 0] == pytest.approx(5.0 - 0.18, abs=0.02)


def test_spherical_rays_hit_wall_and_finite_cylinder_at_analytic_distances():
    terrain = make_terrain("rolling", seed=1000, max_height_m=0)
    terrain.fixed_obstacles = [
        {"kind": "box", "x": 5.0, "y": 0.0, "base": 0, "sx": 2.0, "sy": 2.0, "sz": 5.0},
        {"kind": "pillar", "x": 0.0, "y": 6.0, "base": 0, "height": 4.0, "radius": 1.5},
    ]
    positions = np.array([[[0.0, 0.0, 2.0]]])
    directions = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    distances = spherical_range_sensor(terrain, positions, directions=directions, max_distance=15, drone_radius=0)
    np.testing.assert_allclose(distances[0, 0], [4.0, 4.5, 2.0, 15.0], atol=0.02)


def test_swept_terrain_segment_detects_a_wall_between_clear_endpoints():
    terrain = make_terrain("rolling", seed=1000, max_height_m=0)
    terrain.fixed_obstacles = [
        {"kind": "box", "x": 0.0, "y": 0.0, "base": 0, "sx": 0.2, "sy": 4.0, "sz": 4.0}
    ]
    positions = np.array([[[-0.4, 0.0, 2.0]], [[0.4, 0.0, 2.0]]])
    assert np.min(terrain.clearance(positions[:, 0])) > 0
    assert terrain.swept_clearance(positions, [0.0, 0.02])[0, 0] < 0
