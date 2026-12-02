"""Vectorized drag, wind/gust generation and analytic inter-drone downwash."""
from dataclasses import dataclass, field

import numpy as np

from ..config import VehicleConfig


def rotation_matrix(quaternion):
    """Rotation matrices from unit quaternions [w, x, y, z] with shape (..., 4)."""
    q = np.asarray(quaternion, dtype=float)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), axis=-1).reshape(q.shape[:-1] + (3, 3))


def body_drag_force(velocity, wind, quaternion, vehicle=None):
    """Body-frame linear + quadratic drag returned in the world frame, shape (..., 3)."""
    vehicle = vehicle or VehicleConfig()
    rotation = rotation_matrix(quaternion)
    relative_world = np.asarray(velocity, dtype=float) - np.asarray(wind, dtype=float)
    relative_body = np.einsum("...ji,...j->...i", rotation, relative_world)
    linear = np.asarray(vehicle.drag_linear, dtype=float)
    quadratic = np.asarray(vehicle.drag_quadratic, dtype=float)
    speed = np.linalg.norm(relative_body, axis=-1, keepdims=True)
    force_body = -linear * relative_body - quadratic * speed * relative_body
    return np.einsum("...ij,...j->...i", rotation, force_body)


def downwash_force(positions, k=1.2, sigma_r=0.55, radius=1.2, height=2.5):
    """Vertical downwash force on each drone from teammates above it.

    positions: (B, N, 3). Returns (B, N, 3). The source is the analytic Gaussian wake in the plan;
    a drone exactly underneath another receives the strongest downward force.
    """
    positions = np.asarray(positions, dtype=float)
    displacement = positions[..., None, :, :] - positions[..., :, None, :]  # (B, N target, N source, 3)
    dx, dy, dz = displacement[..., 0], displacement[..., 1], displacement[..., 2]
    horizontal_sq = dx * dx + dy * dy
    active = (dz > 0.0) & (dz < height) & (horizontal_sq < radius * radius)
    magnitude = k * np.exp(-horizontal_sq / (2.0 * sigma_r ** 2)) * (1.0 - dz / height)
    force_z = -np.sum(np.where(active, magnitude, 0.0), axis=-1)
    force = np.zeros_like(positions)
    force[..., 2] = force_z
    return force


@dataclass
class WindField:
    """Mean wind + Ornstein-Uhlenbeck gusts + optional altitude shear and terrain lift."""

    mean: tuple = (3.0, 1.0, 0.0)
    sigma: float = 1.5
    tau_s: float = 2.0
    shear_per_m: float = 0.012
    seed: int = 0
    worlds: int = 1
    gust: np.ndarray | None = None
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self.mean = np.asarray(self.mean, dtype=float)
        self.rng = np.random.default_rng(self.seed)
        if self.gust is None:
            self.gust = np.zeros((self.worlds, 3), dtype=float)
        else:
            self.gust = np.asarray(self.gust, dtype=float).reshape(self.worlds, 3)

    def step(self, dt, mean=None):
        """Advance the OU process exactly for a constant time step."""
        mean = self.mean if mean is None else np.asarray(mean, dtype=float)
        decay = np.exp(-float(dt) / max(self.tau_s, 1e-6))
        noise = self.sigma * np.sqrt(max(1.0 - decay * decay, 0.0))
        self.gust = decay * self.gust + noise * self.rng.standard_normal(self.gust.shape)
        # mean is applied when sampling; the OU state remains a zero-mean perturbation.
        return self.gust

    def at(self, positions, mean=None, terrain_height=None, slope=None):
        """Wind velocity at positions (B, N, 3), broadcasting one gust vector per world."""
        positions = np.asarray(positions, dtype=float)
        mean = self.mean if mean is None else np.asarray(mean, dtype=float)
        base = np.asarray(mean)[None, None, :] + self.gust[:, None, :]
        altitude = positions[..., 2]
        if terrain_height is not None:
            altitude = altitude - np.asarray(terrain_height)
        speedup = 1.0 + self.shear_per_m * np.maximum(altitude, 0.0)
        wind = base * speedup[..., None]
        if slope is not None:
            slope = np.asarray(slope, dtype=float)
            lift = 0.35 * np.sum(slope * wind[..., :2], axis=-1)
            wind[..., 2] += lift
        return wind
