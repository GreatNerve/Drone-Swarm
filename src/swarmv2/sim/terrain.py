"""Deterministic procedural 3D terrain and collision geometry."""
from dataclasses import dataclass, field
import math

import numpy as np

from ..geometry import primitives, signed_distance

TERRAIN_KINDS = ("rolling", "canyon", "pillars", "gates", "dynamic")


def pillar_course_y(x):
    return 2.5 * np.sin((x - 10.0) / 7.0)


@dataclass(frozen=True)
class PassingSphere:
    """Traffic that passes an encounter point at a scheduled time."""

    point: tuple
    velocity: tuple
    encounter_s: float
    radius: float
    altitude_agl: float = 2.0

    def xy(self, time_s):
        return np.asarray(self.point) + (np.asarray(time_s) - self.encounter_s)[..., None] * self.velocity


def _smoothstep(edge0, edge1, value):
    t = np.clip((np.asarray(value, dtype=float) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise(rng, cells, octaves=4, base=3):
    """Multi-octave smooth value noise on a square grid."""
    total = np.zeros((cells, cells), dtype=float)
    amplitude, weight = 1.0, 0.0
    for octave in range(octaves):
        count = base * 2 ** octave + 2
        grid = rng.random((count, count))
        coords = np.linspace(0, count - 1.000001, cells)
        index = coords.astype(int)
        fraction = coords - index
        fraction = fraction * fraction * (3.0 - 2.0 * fraction)
        rows = grid[index] * (1.0 - fraction)[:, None] + grid[index + 1] * fraction[:, None]
        total += amplitude * (rows[:, index] * (1.0 - fraction) + rows[:, index + 1] * fraction)
        weight += amplitude
        amplitude *= 0.5
    return total / weight


@dataclass
class TerrainField:
    kind: str = "rolling"
    seed: int = 0
    size_m: float = 80.0
    cells: int = 81
    max_height_m: float = 7.0
    heights: np.ndarray = field(init=False)
    fixed_obstacles: list = field(default_factory=list)
    dynamic_spheres: list = field(default_factory=list)
    canyon_x: tuple = (-6.0, 20.0)
    canyon_width_m: float = 7.0
    traffic: list[PassingSphere] = field(default_factory=list)

    def __post_init__(self):
        if self.kind not in TERRAIN_KINDS:
            raise ValueError(f"terrain kind must be one of {TERRAIN_KINDS}")
        rng = np.random.default_rng(int(self.seed))
        axis = np.linspace(-self.size_m / 2, self.size_m / 2, self.cells)
        xx, yy = np.meshgrid(axis, axis)
        rolling = self.max_height_m * value_noise(rng, self.cells) ** 1.55
        if self.kind == "canyon":
            inside_x = _smoothstep(self.canyon_x[0] - 5, self.canyon_x[0], xx) * (
                1 - _smoothstep(self.canyon_x[1], self.canyon_x[1] + 5, xx))
            half = self.canyon_width_m / 2
            walls = 5.5 * _smoothstep(half, half + 2.5, np.abs(yy)) * (
                1 - _smoothstep(half + 7, half + 12, np.abs(yy)))
            floor = 1.0 - 0.75 * (1 - _smoothstep(half - 1, half + 1, np.abs(yy)))
            rolling = rolling * (1 - inside_x + inside_x * floor) + inside_x * walls
        if self.kind == "dynamic":
            rolling *= 0.25
            for index in range(4):
                self.dynamic_spheres.append({"radius": 0.7 + 0.15 * index,
                                             "phase": rng.uniform(0, 2 * math.pi),
                                             "speed": rng.uniform(0.25, 0.7),
                                             "lane": -8.0 + 4.0 * index})
        self.heights = rolling
        self._step = self.size_m / (self.cells - 1)
        if self.kind in ("pillars", "gates"):
            self._build_fixed_obstacles(rng)

    def _build_fixed_obstacles(self, rng):
        if self.kind == "pillars":
            placed = []
            while len(placed) < 24:
                x, y = rng.uniform(8, 38), rng.uniform(-26, 26)
                if abs(y - pillar_course_y(x)) < 2.4:
                    continue
                if any(math.hypot(x - item[0], y - item[1]) < 3.0 for item in placed):
                    continue
                placed.append((x, y))
                self.fixed_obstacles.append({"kind": "pillar", "x": float(x), "y": float(y),
                                             "base": float(self.sample(x, y)), "height": float(rng.uniform(6, 12)),
                                             "radius": float(rng.uniform(0.4, 1.0))})
        else:
            for index, x in enumerate((12.0, 24.0, 36.0)):
                self.fixed_obstacles.append({"kind": "gate", "x": x, "y": 0.0,
                                             "base": float(self.sample(x, 0.0)),
                                             "width": 4.5 + index, "height": 3.8, "post": 0.2, "yaw": 0.0})

    def sample(self, x, y):
        """Bilinear height at world coordinates."""
        fx = np.clip((np.asarray(x, dtype=float) + self.size_m / 2) / self._step, 0,
                     self.cells - 1.000001)
        fy = np.clip((np.asarray(y, dtype=float) + self.size_m / 2) / self._step, 0,
                     self.cells - 1.000001)
        ix, iy = fx.astype(int), fy.astype(int)
        ax, ay = fx - ix, fy - iy
        heights = self.heights
        return ((heights[iy, ix] * (1 - ax) + heights[iy, ix + 1] * ax) * (1 - ay)
                + (heights[iy + 1, ix] * (1 - ax) + heights[iy + 1, ix + 1] * ax) * ay)

    def gradient(self, x, y, epsilon=0.4):
        return np.stack(((self.sample(np.asarray(x) + epsilon, y) - self.sample(np.asarray(x) - epsilon, y))
                         / (2 * epsilon),
                         (self.sample(x, np.asarray(y) + epsilon) - self.sample(x, np.asarray(y) - epsilon))
                         / (2 * epsilon)), axis=-1)

    def obstacles(self, time_s=0.0):
        rows = list(self.fixed_obstacles)
        for center, radius in zip(self.sphere_centers(time_s), self.sphere_radii()):
            rows.append({"kind": "sphere", "p": center.tolist(), "radius": radius})
        return rows

    def sphere_radii(self):
        return [sphere["radius"] for sphere in self.dynamic_spheres] + [sphere.radius for sphere in self.traffic]

    def sphere_centers(self, time_s):
        """Continuous obstacle motion with shape time.shape + (spheres, 3)."""
        times = np.asarray(time_s)[..., None]
        phase = np.asarray([sphere["phase"] for sphere in self.dynamic_spheres])
        speed = np.asarray([sphere["speed"] for sphere in self.dynamic_spheres])
        # Keep the original travel speed scale while making the turnarounds continuous.
        x = -5.0 + 20.0 * np.cos(speed * times / np.pi + phase)
        y = np.broadcast_to([sphere["lane"] for sphere in self.dynamic_spheres], x.shape)
        centers = np.stack((x, y, self.sample(x, y) + 2.5), axis=-1)
        if self.traffic:
            xy = np.stack([sphere.xy(time_s) for sphere in self.traffic], axis=-2)
            height = self.sample(xy[..., 0], xy[..., 1]) + [sphere.altitude_agl for sphere in self.traffic]
            centers = np.concatenate((centers, np.concatenate((xy, height[..., None]), axis=-1)), axis=-2)
        return centers

    def collision_primitives(self, time_s=0.0):
        return primitives(self.obstacles(time_s))

    def clearance(self, points, radius=0.18, time_s=0.0):
        """Approximate signed clearance to terrain and static/dynamic obstacles."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        ground = self.sample(points[:, 0], points[:, 1])
        clearance = points[:, 2] - ground - radius
        prims = self.collision_primitives(time_s)
        if prims:
            clearance = np.minimum(clearance, signed_distance(prims, points) - radius)
        return clearance

    def clearance_normal(self, points, radius=0.18, time_s=0.0, epsilon=0.3):
        """World-frame direction of increasing clearance, shape (..., 3).

        Six local clearance probes replace a full dense ray scan for the command shield. This is a
        finite-difference surface normal: it points away from the nearest terrain/obstacle surface and
        is exactly the half-space normal used by the velocity-obstacle projection. The probe count is
        fixed, so cost is independent of terrain resolution and does not branch on world or drone index.
        """
        points = np.asarray(points, dtype=float)
        flat = points.reshape(-1, 3)
        gradient = np.zeros_like(flat)
        for axis in range(3):
            delta = np.zeros((1, 3), dtype=float)
            delta[0, axis] = float(epsilon)
            plus = self.clearance(flat + delta, radius=radius, time_s=time_s)
            minus = self.clearance(flat - delta, radius=radius, time_s=time_s)
            gradient[:, axis] = (plus - minus) / (2.0 * max(float(epsilon), 1e-6))
        norm = np.linalg.norm(gradient, axis=-1, keepdims=True)
        normal = gradient / np.maximum(norm, 1e-9)
        return normal.reshape(points.shape)

    def segment_clearance(self, start, end, samples=24, radius=0.18, time_s=0.0):
        alpha = np.linspace(0.0, 1.0, samples)
        points = np.asarray(start) + alpha[:, None] * (np.asarray(end) - np.asarray(start))
        return float(np.min(self.clearance(points, radius=radius, time_s=time_s)))

    def swept_clearance(self, positions, times, radius=0.18):
        """Minimum clearance along each sampled trajectory segment, including moving obstacles."""
        positions = np.asarray(positions, dtype=float)
        times = np.asarray(times, dtype=float)
        fractions = np.linspace(0.0, 1.0, 5)
        midpoint = positions[:-1, :, None, :] + fractions[None, None, :, None] * np.diff(
            positions, axis=0)[:, :, None, :]
        ground = self.sample(midpoint[..., 0], midpoint[..., 1])
        distance = midpoint[..., 2] - ground
        static = primitives(self.fixed_obstacles)
        if static:
            distance = np.minimum(distance, signed_distance(static, midpoint.reshape(-1, 3)).reshape(distance.shape))
        if self.dynamic_spheres or self.traffic:
            subtimes = times[:-1, None] + np.diff(times)[:, None] * fractions
            centers = self.sphere_centers(subtimes)
            radii = np.asarray(self.sphere_radii())
            moving_dist = np.linalg.norm(midpoint[..., None, :] - centers[:, None, ...], axis=-1) - radii
            distance = np.minimum(distance, moving_dist.min(axis=-1))
        return distance.min(axis=-1) - radius


def make_terrain(kind="rolling", seed=1000, **kwargs):
    return TerrainField(kind=kind, seed=seed, **kwargs)
