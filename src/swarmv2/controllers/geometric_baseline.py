"""SE(3) geometric position/velocity controller with wind feed-forward and an integral term."""
import numpy as np

from ..config import VehicleConfig
from ..sim.aerodynamics import body_drag_force, downwash_force, rotation_matrix

GRAVITY = 9.81


def _vee(matrix):
    return np.stack((matrix[..., 2, 1] - matrix[..., 1, 2],
                     matrix[..., 0, 2] - matrix[..., 2, 0],
                     matrix[..., 1, 0] - matrix[..., 0, 1]), axis=-1) * 0.5


class GeometricBaseline:
    """Classical cooperative hover/track controller used before any learned policy."""

    def __init__(self, vehicle=None, kp=2.8, kd=3.4, ki=0.16, k_attitude=3.4, integral_limit=2.0,
                 max_speed=8.0):
        self.vehicle = vehicle or VehicleConfig()
        self.kp, self.kd, self.ki = float(kp), float(kd), float(ki)
        self.k_attitude = float(k_attitude)
        self.integral_limit = float(integral_limit)
        self.max_speed = float(max_speed)
        self.integral = None

    def reset(self, shape):
        self.integral = np.zeros(tuple(shape) + (3,), dtype=float)

    def act(self, state, target_position, target_velocity=None, wind=None, agility_alpha=0.0):
        position = state.position
        if self.integral is None or self.integral.shape != position.shape:
            self.reset(position.shape[:2])
        target_position = np.broadcast_to(np.asarray(target_position, dtype=float), position.shape)
        target_velocity = (np.zeros_like(position) if target_velocity is None
                           else np.broadcast_to(np.asarray(target_velocity, dtype=float), position.shape))
        wind = np.zeros_like(position) if wind is None else np.broadcast_to(np.asarray(wind, dtype=float),
                                                                             position.shape)
        error = target_position - position
        self.integral = np.clip(self.integral + error * 0.02, -self.integral_limit, self.integral_limit)
        steady_gain = self.ki * (1.0 - np.clip(agility_alpha, 0.0, 1.0))
        desired_acceleration = (self.kp * error + self.kd * (target_velocity - state.velocity)
                                + steady_gain * self.integral)
        relatives = position[..., :, None, :] - position[..., None, :, :]
        distances = np.linalg.norm(relatives, axis=-1, keepdims=True)
        discomfort = np.maximum(4.0 * self.vehicle.radius_m - distances, 0.0)
        desired_acceleration += 6.0 * np.sum(discomfort * relatives / np.maximum(distances, 1e-8), axis=-2)
        desired_acceleration[..., 2] += GRAVITY
        desired_speed = np.linalg.norm(desired_acceleration, axis=-1, keepdims=True)
        desired_acceleration *= np.minimum(1.0, 1.5 * GRAVITY / np.maximum(desired_speed, 1e-9))
        desired_force = self.vehicle.mass_kg * desired_acceleration
        desired_force -= body_drag_force(state.velocity, wind, state.quaternion, self.vehicle)
        desired_force -= downwash_force(position)
        # This controller stays upright even when a fast-moving reference requests a sharp descent.
        vertical = np.maximum(desired_force[..., 2:], 0.25 * self.vehicle.mass_kg * GRAVITY)
        horizontal = desired_force[..., :2]
        max_horizontal = vertical * np.tan(np.radians(40))
        ratio = max_horizontal / np.maximum(np.linalg.norm(horizontal, axis=-1, keepdims=True), 1e-9)
        desired_force = np.concatenate((horizontal * np.minimum(ratio, 1.0), vertical), axis=-1)
        thrust = np.linalg.norm(desired_force, axis=-1, keepdims=True)
        body_z = desired_force / np.maximum(thrust, 1e-9)
        heading = target_velocity[..., :2]
        speed = np.linalg.norm(heading, axis=-1, keepdims=True)
        yaw = np.where(speed > 0.05, np.arctan2(heading[..., 1:2], heading[..., :1]), 0.0)
        heading_vector = np.concatenate((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=-1)
        body_x = heading_vector - np.sum(heading_vector * body_z, axis=-1, keepdims=True) * body_z
        body_x /= np.maximum(np.linalg.norm(body_x, axis=-1, keepdims=True), 1e-8)
        body_y = np.cross(body_z, body_x)
        desired_rotation = np.stack((body_x, body_y, body_z), axis=-1)
        current_rotation = rotation_matrix(state.quaternion)
        rotation_error = _vee(np.swapaxes(desired_rotation, -1, -2) @ current_rotation
                              - np.swapaxes(current_rotation, -1, -2) @ desired_rotation)
        rates = np.clip(-self.k_attitude * rotation_error - 0.18 * state.angular_velocity, -8.0, 8.0)
        collective = np.clip(thrust[..., 0] / self.vehicle.max_total_thrust_n, 0.0, 1.0)
        return np.concatenate((collective[..., None], rates), axis=-1)
