"""Layer 1 terrain: heightfield, analytic primitives, clearance, raycasts, moving obstacles, seeds."""
import math

import numpy as np
import pytest
import torch

from swarmv2.sim.terrain import FAMILIES, Terrain, make_terrain

F64 = torch.float64
SIZE = 40.0


def plane(n_worlds=1, ax=0.0, ay=0.0, c=0.0, n=21, **prims):
    axis = np.linspace(-SIZE / 2, SIZE / 2, n)
    x, y = np.meshgrid(axis, axis)
    heights = np.stack([ax * x + ay * y + c] * n_worlds)
    return Terrain.from_lists(SIZE, heights=heights, n_worlds=n_worlds, dtype=F64, **prims)


def one(rows, n_worlds=1):
    return [list(rows)] * n_worlds


def cast(terrain, origin, direction, max_range=20.0):
    o = torch.tensor(origin, dtype=F64).expand(terrain.n_worlds, 1, 3)
    d = torch.tensor(direction, dtype=F64)
    d = (d / d.norm()).expand(terrain.n_worlds, 1, 1, 3)
    return terrain.raycast(o, d, max_range)[:, 0, 0]


def test_height_matches_plane_and_tilted_plane():
    generator = torch.Generator().manual_seed(0)
    xy = (torch.rand(2, 50, 2, generator=generator, dtype=F64) - 0.5) * 30
    flat = plane(2, c=1.5)
    assert torch.allclose(flat.height(xy), torch.full((2, 50), 1.5, dtype=F64))
    tilt = plane(2, ax=0.3, ay=-0.1, c=1.0)
    assert torch.allclose(tilt.height(xy), 0.3 * xy[..., 0] - 0.1 * xy[..., 1] + 1.0, atol=1e-12)
    _, gx, gy = tilt.height_and_grad(xy)
    assert torch.allclose(gx, torch.full_like(gx, 0.3)) and torch.allclose(gy, torch.full_like(gy, -0.1))


def test_raycast_sphere_matches_analytic():
    t = plane(spheres=one([(5, 0, 2, 1.0, 0, 0, 0, 0)]), c=-50.0)
    assert cast(t, (0, 0, 2), (1, 0, 0)).item() == pytest.approx(4.0, abs=1e-9)
    a = 0.1
    expected = 5 * math.cos(a) - math.sqrt(1 - (5 * math.sin(a)) ** 2)
    assert cast(t, (0, 0, 2), (math.cos(a), math.sin(a), 0)).item() == pytest.approx(expected, abs=1e-9)
    assert cast(t, (0, 0, 2), (1, 1, 0)).item() == 20.0
    assert cast(t, (0, 0, 2), (-1, 0, 0)).item() == 20.0
    assert cast(t, (5, 0, 2), (1, 0, 0)).item() == 0.0


def test_raycast_cylinder_matches_analytic():
    t = plane(cylinders=one([(5, 0, -1, 10, 1.0)]), c=-50.0)
    assert cast(t, (0, 0, 3), (1, 0, 0)).item() == pytest.approx(4.0, abs=1e-9)
    a = 0.1
    expected = 5 * math.cos(a) - math.sqrt(1 - (5 * math.sin(a)) ** 2)
    assert cast(t, (0, 0, 3), (math.cos(a), math.sin(a), 0.0)).item() == pytest.approx(expected, abs=1e-9)
    assert cast(t, (5, 0.3, 15), (0, 0, -1)).item() == pytest.approx(5.0, abs=1e-9)
    assert cast(t, (0, 0, 11), (1, 0, 0)).item() == 20.0
    assert cast(t, (0, 0, 8), (1, 0, 1)).item() == 20.0
    descending = cast(t, (0, 0, 8), (1, 0, -0.5))
    assert descending.item() == pytest.approx(4 * math.sqrt(1 + 0.25), abs=1e-9)


def test_raycast_box_matches_analytic_axis_aligned_and_yawed():
    t = plane(boxes=one([(6, 0, 2, 1.0, 2.0, 1.0, 0.0)]), c=-50.0)
    assert cast(t, (0, 0, 2), (1, 0, 0)).item() == pytest.approx(5.0, abs=1e-9)
    assert cast(t, (6, -10, 2), (0, 1, 0)).item() == pytest.approx(8.0, abs=1e-9)
    assert cast(t, (6, 0, 10), (0, 0, -1)).item() == pytest.approx(7.0, abs=1e-9)
    assert cast(t, (0, 3, 2), (1, 0, 0)).item() == 20.0
    diamond = plane(boxes=one([(6, 0, 2, 1.0, 1.0, 1.0, math.pi / 4)]), c=-50.0)
    assert cast(diamond, (0, 0, 2), (1, 0, 0)).item() == pytest.approx(6 - math.sqrt(2), abs=1e-9)


def test_raycast_ground_flat_tilted_and_below():
    flat = plane(c=0.0)
    assert cast(flat, (0, 0, 3), (0.6, 0, -0.8)).item() == pytest.approx(3.75, abs=1e-9)
    assert cast(flat, (0, 0, 3), (1, 0, 0.3)).item() == 20.0
    assert cast(flat, (0, 0, -1), (1, 0, 0)).item() == 0.0
    tilt = plane(ax=0.2)
    assert cast(tilt, (0, 0, 3), (0.6, 0, -0.8)).item() == pytest.approx(3 / 0.92, abs=1e-9)
    assert cast(tilt, (0, 0, 3), (0, 0, -1)).item() == pytest.approx(3.0, abs=1e-9)


def test_clearance_and_direction_for_known_setup():
    t = plane(cylinders=one([(5, 0, -1, 10, 1.0)]), boxes=one([(-6, 0, 2, 1.0, 1.0, 1.0, 0.0)]),
              spheres=one([(0, 8, 3, 1.0, 0, 0, 0, 0)]))
    pts = torch.tensor([[2, 0, 3], [2, 0, 0.5], [-4, 0, 2], [0, 5, 3], [0, 8.5, 3], [5.5, 0, 4]], dtype=F64)
    dist, direction = t.clearance(pts[None])
    assert torch.allclose(dist[0], torch.tensor([2.0, 0.5, 1.0, 2.0, -0.5, -0.5], dtype=F64))
    expected = torch.tensor([[1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=F64)
    assert torch.allclose(direction[0], expected, atol=1e-9)


def test_clearance_to_tilted_ground_is_perpendicular_distance():
    t = plane(ax=1.0)
    dist, direction = t.clearance(torch.tensor([[[0.0, 0.0, 1.0]]], dtype=F64))
    assert dist.item() == pytest.approx(1 / math.sqrt(2))
    assert torch.allclose(direction[0, 0], torch.tensor([1.0, 0.0, -1.0], dtype=F64) / math.sqrt(2))


def test_masks_across_worlds_with_different_counts():
    balls = [[(5, 0, 2, 1.0, 0, 0, 0, 0)], [(5, 0, 2, 1.0, 0, 0, 0, 0), (0, 5, 2, 1.0, 0, 0, 0, 0)], []]
    t = plane(3, c=-50.0, spheres=balls)
    assert t.sph.shape[:2] == (3, 2) and t.sph_mask.sum(1).tolist() == [1, 2, 0]
    assert cast(t, (0, 0, 2), (1, 0, 0)).tolist() == [pytest.approx(4.0), pytest.approx(4.0), 20.0]
    assert cast(t, (0, 0, 2), (0, 1, 0)).tolist() == [20.0, pytest.approx(4.0), 20.0]
    point = torch.tensor([[[0.0, 5.0, 2.0]]] * 3, dtype=F64)
    dist, _ = t.clearance(point)
    assert dist[:, 0].tolist() == [pytest.approx(math.hypot(5, 5) - 1.0), pytest.approx(-1.0), pytest.approx(52.0)]


def test_moving_spheres_straight_and_curved():
    t = plane(spheres=one([(0, 0, 3, 0.5, 2.0, 0, 0, 0), (0, 0, 3, 0.5, 2.0, 0, 0, 0.5)]), c=-50.0)
    for _ in range(100):
        t.step(0.01)
    assert torch.allclose(t.sph[0, 0, :3], torch.tensor([2.0, 0.0, 3.0], dtype=F64))
    radius = 2.0 / 0.5
    center = torch.tensor([0.0, radius], dtype=F64)
    assert (t.sph[0, 1, :2] - center).norm().item() == pytest.approx(radius, abs=1e-9)
    assert t.sph[0, 1, 4:6].norm().item() == pytest.approx(2.0, abs=1e-9)
    t = plane(spheres=one([(SIZE / 2 - 0.1, 0, 3, 0.5, 2.0, 0, 0, 0)]), c=-50.0)
    t.step(0.1)
    assert t.sph[0, 0, 0] < SIZE / 2 and t.sph[0, 0, 4] < 0


def test_same_seed_gives_same_terrain_and_different_seed_differs():
    a, b = make_terrain("mixed", [3, 3, 4]), make_terrain("mixed", [3, 3, 4])
    for name in ("heights", "cyl", "box", "sph", "cyl_mask", "box_mask", "sph_mask"):
        assert torch.equal(getattr(a, name), getattr(b, name))
    assert torch.equal(a.heights[0], a.heights[1]) and not torch.equal(a.heights[0], a.heights[2])
    mixed = make_terrain("mixed", [7])
    assert torch.equal(make_terrain(mixed.families[0], [7]).heights, mixed.heights)


def test_every_family_builds_finite_terrain_with_expected_primitives():
    for family in FAMILIES:
        t = make_terrain(family, [11, 12, 13, 14])
        assert torch.isfinite(t.heights).all() and t.heights.shape == (4, 81, 81)
        counts = {"pillars": t.cyl_mask, "canyon": t.box_mask, "gates": t.box_mask, "dynamic": t.sph_mask}
        if family in counts:
            assert (counts[family].sum(1) > 0).all()
    assert make_terrain("rolling", [5]).heights.max() > 1.0


def test_shapes_at_four_worlds_eight_drones():
    t = make_terrain("mixed", [0, 1, 2, 3])
    pos = torch.zeros(4, 8, 3)
    pos[..., 2] = 3.0
    dist, direction = t.clearance(pos)
    assert dist.shape == (4, 8) and direction.shape == (4, 8, 3)
    assert torch.allclose(direction.norm(dim=-1), torch.ones(4, 8), atol=1e-5)
    dirs = torch.zeros(4, 8, 6, 3)
    dirs[..., 0] = 1.0
    assert t.raycast(pos, dirs, 10.0).shape == (4, 8, 6)
    assert t.height(pos[..., :2]).shape == (4, 8)


def test_split_check_rejects_wrong_seed_range():
    make_terrain("rolling", [1500], split="validation")
    with pytest.raises(ValueError):
        make_terrain("rolling", [1500], split="train")
    with pytest.raises(ValueError):
        make_terrain("nonsense", [1])


@pytest.mark.parametrize("family", ["canyon", "gates"])
def test_route_is_clear(family):
    """Route points clear static obstacles by more than a COLUMN's half-width (0) + collision radius + margin."""
    t = make_terrain(family, range(100000, 100030))
    xy, cap = t.route[..., :2], t.route[..., 2]
    z = t.height(xy) + cap.clamp(1.0, 3.0)
    clear = t.clearance(torch.cat((xy, z[..., None]), -1), ground=False, moving=False)[0]
    valid = torch.arange(xy.shape[1])[None] < t.route_n[:, None]
    assert float(clear[valid].min()) > 0.35 + 0.6
    assert torch.all(t.route_len > 40.0) and torch.all(t.route[torch.arange(30), (t.route_start / 0.5).long(), :2].norm(dim=-1) < 1.0)
