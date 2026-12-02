"""Toggleable velocity-obstacle / half-space safety projection for CTBR commands.

The shield is deliberately a command filter. It never changes the physics state and it never hides a
collision repair inside the integrator. A command is modified only when the measured local clearance
shows an imminent closing motion (or an already critical clearance). The avoidance direction is
converted into a bounded attitude target and a rate-damping loop, rather than a constant body-rate
offset; the latter would keep rotating the vehicle for as long as a wall stayed close.
"""
from dataclasses import dataclass

import numpy as np

from ..sim.aerodynamics import rotation_matrix


@dataclass(frozen=True)
class ShieldConfig:
    enabled: bool = True
    horizon_s: float = 0.6
    activation_clearance_m: float = 1.2
    minimum_clearance_m: float = 0.45
    avoidance_gain: float = 2.4
    max_tilt_rad: float = 0.32
    attitude_gain: float = 7.0
    rate_damping: float = 0.35
    blend: float = 0.85


def project_velocity(desired, normal, minimum_speed=0.0):
    """Project desired velocity onto the half-space n.v >= minimum_speed."""
    desired = np.asarray(desired, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    violation = minimum_speed - np.sum(desired * normal, axis=-1)
    return desired + np.maximum(violation, 0.0)[..., None] * normal


def project_ctbr(action, body_avoidance, activation):
    """Bias roll/pitch toward a body-frame collision-free direction while preserving collective.

    This helper is retained for callers that already provide a *unit* body-frame avoidance direction.
    The full shield uses ``_attitude_rate_command`` so repeated calls converge to an attitude instead of
    integrating a constant rate forever.
    """
    action = np.asarray(action, dtype=float).copy()
    body_avoidance = np.asarray(body_avoidance, dtype=float)
    horizontal = body_avoidance[..., :2]
    scale = np.linalg.norm(horizontal, axis=-1, keepdims=True)
    direction = horizontal / np.maximum(scale, 1e-9)
    desired_roll = -direction[..., 1]
    desired_pitch = direction[..., 0]
    active = (np.asarray(activation, dtype=bool)[..., None] & (scale > 1e-6))
    correction = np.stack((desired_roll, desired_pitch, np.zeros_like(desired_roll)), axis=-1)
    action[..., 1:4] = np.where(active, 3.8 * correction, action[..., 1:4])
    action[..., 0] = np.clip(action[..., 0] + np.where(active[..., 0], 0.08, 0.0), 0.0, 1.0)
    return action


def _roll_pitch(quaternion):
    """Current roll and pitch from a (..., 4) unit quaternion."""
    rotation = rotation_matrix(quaternion)
    roll = np.arctan2(rotation[..., 2, 1], rotation[..., 2, 2])
    pitch = np.arcsin(np.clip(-rotation[..., 2, 0], -1.0, 1.0))
    return roll, pitch


def _attitude_rate_command(state, outward_body, urgency, config):
    """Rate command that drives roll/pitch toward a bounded avoidance attitude."""
    roll, pitch = _roll_pitch(state.quaternion)
    direction = np.asarray(outward_body, dtype=float)
    lateral = direction[..., :2]
    scale = np.linalg.norm(lateral, axis=-1, keepdims=True)
    unit = lateral / np.maximum(scale, 1e-9)
    tilt = config.max_tilt_rad * np.clip(urgency, 0.0, 1.0)
    desired_roll = np.clip(-unit[..., 1] * tilt, -config.max_tilt_rad, config.max_tilt_rad)
    desired_pitch = np.clip(unit[..., 0] * tilt, -config.max_tilt_rad, config.max_tilt_rad)
    roll_rate = config.attitude_gain * (desired_roll - roll) - config.rate_damping * state.angular_velocity[..., 0]
    pitch_rate = config.attitude_gain * (desired_pitch - pitch) - config.rate_damping * state.angular_velocity[..., 1]
    command = np.stack((roll_rate, pitch_rate), axis=-1)
    return np.clip(command, -6.0, 6.0), scale[..., 0] > 1e-4


class VelocityObstacleShield:
    """Explicit shield with no hidden collision repair inside the physics engine."""

    def __init__(self, config=None):
        self.config = config or ShieldConfig()
        self.interventions = 0

    def reset(self):
        self.interventions = 0

    def apply(self, action, state, ray_clearances=None, ray_directions=None, clearance=None,
              clearance_normal=None):
        """Filter a CTBR batch.

        ``clearance_normal`` is a world-frame unit vector pointing from the nearest surface toward the
        drone (the direction of increasing clearance). It can come from finite-difference clearance
        probes, LiDAR normals or any other local sensor. If only ray directions are available, the
        nearest ray's opposite direction is used as the outward normal.
        """
        action = np.asarray(action, dtype=float)
        if not self.config.enabled:
            return action, np.zeros(action.shape[:-1], dtype=bool)
        batch, drones = action.shape[:2]
        if clearance is None and ray_clearances is not None and ray_directions is not None:
            clearance = np.min(ray_clearances, axis=-1)
        if clearance is None:
            clearance = np.full((batch, drones), self.config.activation_clearance_m)
        clearance = np.asarray(clearance, dtype=float).reshape(batch, drones)
        clearance = np.maximum(clearance, 0.0)
        approach = np.zeros((batch, drones), dtype=float)
        outward = np.zeros((batch, drones, 3), dtype=float)
        has_normal = np.zeros((batch, drones), dtype=bool)
        if clearance_normal is not None:
            candidate = np.asarray(clearance_normal, dtype=float)
            candidate = np.broadcast_to(candidate, (batch, drones, 3))
            norm = np.linalg.norm(candidate, axis=-1)
            has_normal = norm > 1e-6
            outward = candidate / np.maximum(norm[..., None], 1e-9)
            approach = np.maximum(-np.sum(np.asarray(state.velocity) * outward, axis=-1), 0.0)
        if ray_clearances is not None and ray_directions is not None:
            nearest = np.argmin(ray_clearances, axis=-1)
            directions = np.asarray(ray_directions, dtype=float)
            if directions.ndim == 2:
                directions = np.broadcast_to(directions, (batch, drones) + directions.shape)
            else:
                directions = np.broadcast_to(directions, (batch, drones, directions.shape[-2], 3))
            to_surface = np.take_along_axis(directions, nearest[..., None, None].repeat(3, axis=-1),
                                            axis=-2)[..., 0, :]
            ray_outward = -to_surface / np.maximum(np.linalg.norm(to_surface, axis=-1, keepdims=True), 1e-9)
            use_ray = ~has_normal & (np.asarray(ray_clearances).min(axis=-1) < self.config.activation_clearance_m)
            outward = np.where(use_ray[..., None], ray_outward, outward)
            has_normal |= use_ray
            approach = np.where(use_ray, np.maximum(-np.sum(np.asarray(state.velocity) * outward, axis=-1), 0.0),
                                approach)
        if not np.any(has_normal):
            return action, np.zeros(action.shape[:-1], dtype=bool)

        # TTC is only meaningful while closing; a hovering vehicle beside a wall is left alone unless
        # it has entered the critical-clearance shell.
        ttc = clearance / np.maximum(approach, 0.05)
        closing_risk = (clearance < self.config.activation_clearance_m) & (approach > 0.05) & \
            (ttc < self.config.horizon_s)
        critical = clearance < self.config.minimum_clearance_m
        active = has_normal & (closing_risk | critical)
        urgency = np.maximum(1.0 - ttc / max(self.config.horizon_s, 1e-6),
                             np.clip((self.config.minimum_clearance_m - clearance) /
                                     max(self.config.minimum_clearance_m, 1e-6), 0.0, 1.0))
        body_direction = np.einsum("...ji,...j->...i", rotation_matrix(state.quaternion), outward)
        rates, lateral = _attitude_rate_command(state, body_direction, urgency, self.config)
        active &= lateral

        projected = action.copy()
        blend = np.where(active, self.config.blend * np.clip(urgency, 0.0, 1.0), 0.0)[..., None]
        projected[..., 1:3] = (1.0 - blend) * action[..., 1:3] + blend * rates
        projected[..., 3] = np.where(active, action[..., 3] * (1.0 - 0.25 * blend[..., 0]), action[..., 3])
        # A surface below the vehicle cannot be avoided by rolling or pitching; add a small bounded
        # collective correction when the outward normal has a strong vertical component.
        climb = active & (outward[..., 2] > 0.2)
        projected[..., 0] = np.clip(projected[..., 0] + np.where(climb, 0.06 * urgency, 0.0), 0.0, 1.0)
        changed = np.any(np.abs(projected - action) > 1e-8, axis=-1)
        self.interventions += int(changed.sum())
        return projected, changed
