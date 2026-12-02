"""NumPy state interface backed by the shared PyTorch plant."""
from dataclasses import dataclass

import numpy as np
import torch

from ..config import VehicleConfig
from .aerodynamics import rotation_matrix
from .torch_physics import CONTROL_DT_S, GRAVITY, PHYSICS_SUBSTEPS, TorchSwarmState, torch_step


@dataclass
class SwarmState:
    position: np.ndarray
    velocity: np.ndarray
    quaternion: np.ndarray
    angular_velocity: np.ndarray
    motor_thrust: np.ndarray

    def __post_init__(self):
        for name in ("position", "velocity", "quaternion", "angular_velocity", "motor_thrust"):
            value = np.asarray(getattr(self, name), dtype=float)
            setattr(self, name, value)
        shape = self.position.shape
        if len(shape) != 3 or shape[-1] != 3:
            raise ValueError("position must have shape (B, N, 3)")
        expected = self.position.shape[:-1]
        if self.velocity.shape != shape or self.quaternion.shape != expected + (4,) or \
                self.angular_velocity.shape != shape or self.motor_thrust.shape != expected + (4,):
            raise ValueError("inconsistent swarm state shapes")
        self.quaternion = self.quaternion / np.maximum(
            np.linalg.norm(self.quaternion, axis=-1, keepdims=True), 1e-12)

    @property
    def shape(self):
        return self.position.shape[:2]

    def copy(self):
        return SwarmState(self.position.copy(), self.velocity.copy(), self.quaternion.copy(),
                          self.angular_velocity.copy(), self.motor_thrust.copy())

    @classmethod
    def hover(cls, worlds, drones, altitude=5.0, vehicle=None):
        vehicle = vehicle or VehicleConfig()
        position = np.zeros((worlds, drones, 3), dtype=float)
        position[..., 2] = altitude
        quaternion = np.zeros((worlds, drones, 4), dtype=float)
        quaternion[..., 0] = 1.0
        motors = np.full((worlds, drones, 4), vehicle.mass_kg * GRAVITY / 4.0)
        return cls(position, np.zeros_like(position), quaternion, np.zeros_like(position), motors)


def quaternion_multiply(left, right):
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack((lw * rw - lx * rx - ly * ry - lz * rz,
                     lw * rx + lx * rw + ly * rz - lz * ry,
                     lw * ry - lx * rz + ly * rw + lz * rx,
                     lw * rz + lx * ry - ly * rx + lz * rw), axis=-1)


def step(state, action, wind=None, vehicle=None, dt=CONTROL_DT_S, substeps=PHYSICS_SUBSTEPS, downwash=True):
    """Advance either the NumPy state or the native, differentiable Torch state."""
    if isinstance(state, TorchSwarmState):
        return torch_step(state, action, wind, vehicle, dt, substeps, downwash)
    values = (state.position, state.velocity, state.quaternion, state.angular_velocity, state.motor_thrust)
    with torch.no_grad():
        native = TorchSwarmState(*(torch.from_numpy(np.ascontiguousarray(value)) for value in values))
        advanced = torch_step(native, action, wind, vehicle, dt, substeps, downwash)
    return SwarmState(advanced.position.numpy(), advanced.velocity.numpy(), advanced.quaternion.numpy(),
                      advanced.angular_velocity.numpy(), advanced.motor_thrust.numpy())

def diagnostics(state, wind=None, vehicle=None):
    """Live telemetry useful to the controller, verifier and viewer."""
    vehicle = vehicle or VehicleConfig()
    wind = np.zeros_like(state.position) if wind is None else np.asarray(wind, dtype=float)
    rotation = rotation_matrix(state.quaternion)
    up = rotation @ np.asarray([0.0, 0.0, 1.0])
    tilt = np.degrees(np.arccos(np.clip(up[..., 2], -1.0, 1.0)))
    return {"speed_mps": np.linalg.norm(state.velocity, axis=-1),
            "tilt_deg": tilt,
            "thrust_n": np.sum(state.motor_thrust, axis=-1),
            "airspeed_mps": np.linalg.norm(state.velocity - wind, axis=-1)}
