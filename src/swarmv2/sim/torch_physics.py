"""Shared differentiable 6-DoF plant for the controller, viewer, benchmark and training."""
from dataclasses import dataclass
import math

import torch

from ..config import VehicleConfig

GRAVITY = 9.81
CONTROL_DT_S = 0.02
PHYSICS_SUBSTEPS = 5


@dataclass
class TorchSwarmState:
    position: torch.Tensor
    velocity: torch.Tensor
    quaternion: torch.Tensor
    angular_velocity: torch.Tensor
    motor_thrust: torch.Tensor

    @classmethod
    def hover(cls, worlds, drones, altitude=5.0, vehicle=None, *, device=None, dtype=torch.float32):
        vehicle = vehicle or VehicleConfig()
        position = torch.zeros((worlds, drones, 3), device=device, dtype=dtype)
        position[..., 2] = altitude
        quaternion = position.new_zeros((worlds, drones, 4))
        quaternion[..., 0] = 1.0
        mass = _world_scalar(vehicle.mass_kg, position)
        motors = (mass * GRAVITY / 4.0).expand(worlds, drones, 4).clone()
        return cls(position, torch.zeros_like(position), quaternion, torch.zeros_like(position), motors)

    @property
    def shape(self):
        return self.position.shape[:2]

    def to(self, device=None, dtype=None):
        return TorchSwarmState(*(value.to(device=device, dtype=dtype) for value in (
            self.position, self.velocity, self.quaternion, self.angular_velocity, self.motor_thrust)))


def _parameter(value, reference):
    return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


def _world_scalar(value, reference):
    value = _parameter(value, reference)
    if value.ndim == 0:
        return value
    if value.shape == (reference.shape[0], 1):
        return value.unsqueeze(-1)
    raise ValueError("expected a scalar or one value per world with shape (B, 1)")


def _world_axes(value, reference):
    value = _parameter(value, reference)
    if value.shape == (3,):
        return value
    if value.shape in ((reference.shape[0], 1, 1), (reference.shape[0], 1, 3)):
        return value
    if value.shape == (reference.shape[0], 1):
        return value.unsqueeze(-1)
    raise ValueError("expected three axis coefficients or per-world values with shape (B, 1[, 1 or 3])")


def quaternion_multiply(left, right):
    lw, lx, ly, lz = torch.unbind(left, dim=-1)
    rw, rx, ry, rz = torch.unbind(right, dim=-1)
    return torch.stack((lw * rw - lx * rx - ly * ry - lz * rz,
                        lw * rx + lx * rw + ly * rz - lz * ry,
                        lw * ry - lx * rz + ly * rw + lz * rx,
                        lw * rz + lx * ry - ly * rx + lz * rw), dim=-1)


def rotation_matrix(quaternion):
    q = quaternion / torch.clamp(torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True), min=1e-12)
    w, x, y, z = torch.unbind(q, dim=-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))


def body_drag_force(velocity, wind, quaternion, vehicle):
    rotation = rotation_matrix(quaternion)
    return _drag(velocity - wind, rotation, _world_axes(vehicle.drag_linear, velocity),
                 _world_axes(vehicle.drag_quadratic, velocity))


def _drag(relative, rotation, linear, quadratic):
    relative_body = (rotation.transpose(-1, -2) @ relative.unsqueeze(-1)).squeeze(-1)
    speed = torch.linalg.vector_norm(relative_body, dim=-1, keepdim=True)
    force_body = -linear * relative_body - quadratic * speed * relative_body
    return (rotation @ force_body.unsqueeze(-1)).squeeze(-1)


def downwash_force(positions, k=1.2, sigma_r=0.55, radius=1.2, height=2.5):
    displacement = positions[..., None, :, :] - positions[..., :, None, :]
    dx, dy, dz = displacement[..., 0], displacement[..., 1], displacement[..., 2]
    horizontal_sq = dx * dx + dy * dy
    active = (dz > 0.0) & (dz < height) & (horizontal_sq < radius * radius)
    magnitude = k * torch.exp(-horizontal_sq / (2.0 * sigma_r ** 2)) * (1.0 - dz / height)
    force_z = -torch.sum(torch.where(active, magnitude, torch.zeros_like(magnitude)), dim=-1)
    zeros = torch.zeros_like(force_z)
    return torch.stack((zeros, zeros, force_z), dim=-1)


def _motor_target(common, rate_command, omega, vehicle, inertia, arm):
    torque = inertia * (vehicle.rate_gain * (rate_command - omega) - vehicle.rate_damping * omega)
    roll, pitch, yaw = torch.unbind(torque / (4.0 * arm), dim=-1)
    yaw = yaw / 0.15
    differential = torch.stack((roll + pitch + yaw, roll - pitch - yaw,
                                -roll + pitch - yaw, -roll - pitch + yaw), dim=-1)
    return (common + differential).clamp(0.0, vehicle.max_motor_thrust_n)


def _body_torque(motors, arm):
    f0, f1, f2, f3 = torch.unbind(motors, dim=-1)
    return torch.stack((arm * (f0 + f1 - f2 - f3), arm * (f0 - f1 + f2 - f3),
                        0.15 * arm * (f0 - f1 - f2 + f3)), dim=-1)


def _derivative(state, wind, mass, inertia, linear, quadratic, arm, wake, gravity):
    rotation = rotation_matrix(state.quaternion)
    lift = state.motor_thrust.sum(dim=-1, keepdim=True)
    thrust_world = rotation[..., :, 2] * lift
    drag = _drag(state.velocity - wind, rotation, linear, quadratic)
    wake_force = downwash_force(state.position) if wake is True else wake
    acceleration = (thrust_world + drag + wake_force) / mass + gravity
    zeros = torch.zeros_like(state.quaternion[..., :1])
    quaternion_rate = 0.5 * quaternion_multiply(state.quaternion,
                                                torch.cat((zeros, state.angular_velocity), dim=-1))
    gyroscopic = torch.cross(state.angular_velocity, state.angular_velocity * inertia, dim=-1)
    angular_acceleration = (_body_torque(state.motor_thrust, arm) - gyroscopic
                            - 0.015 * state.angular_velocity) / inertia
    return state.velocity, acceleration, quaternion_rate, angular_acceleration


def _rk4(state, derivative, motors_half, motors_end, dt):
    def combine(base, delta, motors):
        return TorchSwarmState(base.position + delta[0], base.velocity + delta[1],
                               base.quaternion + delta[2], base.angular_velocity + delta[3],
                               motors)

    k1 = derivative(state)
    k2 = derivative(combine(state, tuple(0.5 * dt * item for item in k1), motors_half))
    k3 = derivative(combine(state, tuple(0.5 * dt * item for item in k2), motors_half))
    k4 = derivative(combine(state, tuple(dt * item for item in k3), motors_end))
    delta = tuple(dt / 6.0 * (a + 2 * b + 2 * c + d) for a, b, c, d in zip(k1, k2, k3, k4))
    quaternion = state.quaternion + delta[2]
    quaternion = quaternion / torch.clamp(torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True),
                                          min=1e-12)
    return TorchSwarmState(state.position + delta[0], state.velocity + delta[1], quaternion,
                           state.angular_velocity + delta[3], motors_end)


def torch_step(state, action, wind=None, vehicle=None, dt=CONTROL_DT_S, substeps=PHYSICS_SUBSTEPS,
               downwash=True):
    """Advance (B, N, ...) by one CTBR control tick. Thrust fraction and body rates are bounded."""
    vehicle = vehicle or VehicleConfig()
    position = state.position
    action = _parameter(action, position)
    if action.shape != position.shape[:-1] + (4,):
        raise ValueError("CTBR action must have shape (B, N, 4)")
    if dt <= 0 or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("dt and substeps must be positive")
    wind = position.new_zeros(3) if wind is None else _parameter(wind, position)
    if wind.ndim == 2 and wind.shape[0] == position.shape[0]:
        wind = wind.unsqueeze(1)
    try:
        wind = torch.broadcast_to(wind, position.shape)
    except RuntimeError as error:
        raise ValueError("wind must broadcast to (B, N, 3)") from error
    wake = (downwash if downwash is True and position.shape[1] > 1 else
            0.0 if isinstance(downwash, bool) else _parameter(downwash, position))
    mass = _world_scalar(vehicle.mass_kg, position)
    lag = _world_scalar(vehicle.motor_lag_s, position)
    inertia = _world_axes(vehicle.inertia_kg_m2, position)
    linear = _world_axes(vehicle.drag_linear, position)
    quadratic = _world_axes(vehicle.drag_quadratic, position)
    arm = vehicle.arm_m / math.sqrt(2.0)
    gravity = position.new_tensor([0.0, 0.0, -GRAVITY])
    common = action[..., :1].clamp(0.0, 1.0) * vehicle.max_motor_thrust_n
    rate_command = action[..., 1:].clamp(-20.0, 20.0)
    substep_dt = dt / substeps
    alpha_half = -torch.expm1(-0.5 * substep_dt / lag.clamp_min(1e-6))
    alpha_full = -torch.expm1(-substep_dt / lag.clamp_min(1e-6))

    def derivative(value):
        return _derivative(value, wind, mass, inertia, linear, quadratic, arm, wake, gravity)

    current = state
    for _ in range(substeps):
        target = _motor_target(common, rate_command, current.angular_velocity, vehicle, inertia, arm)
        initial = current.motor_thrust
        half = torch.lerp(initial, target, alpha_half)
        end = torch.lerp(initial, target, alpha_full)
        current = _rk4(current, derivative, half, end, substep_dt)
    return current
