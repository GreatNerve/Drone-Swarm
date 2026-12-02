"""Framework-free observation construction shared by NumPy and PyTorch code."""
import numpy as np

from ..sim.aerodynamics import rotation_matrix

EGO_FEATURE_NAMES = (
    "body_position_error_x", "body_position_error_y", "body_position_error_z",
    "body_velocity_x", "body_velocity_y", "body_velocity_z",
    "body_gravity_x", "body_gravity_y", "body_gravity_z",
    "omega_x", "omega_y", "omega_z",
    "integral_error_x", "integral_error_y", "integral_error_z",
    "wind_estimate_x", "wind_estimate_y", "wind_estimate_z",
    "agility_alpha", "cruise_speed_cap", "target_agl", "previous_collective",
)


def ego_features(state, target_position, target_velocity, wind_estimate, integral_error,
                 agility_alpha=0.0, cruise_speed_cap=3.0, target_agl=3.0, previous_action=None):
    """Return (B, N, 22) canonical ego observations in the body frame."""
    rotation = rotation_matrix(state.quaternion)
    position_error = np.asarray(target_position, dtype=float) - state.position
    body_position_error = np.einsum("...ji,...j->...i", rotation, position_error)
    body_velocity = np.einsum("...ji,...j->...i", rotation, state.velocity)
    world_gravity = np.zeros_like(state.position)
    world_gravity[..., 2] = -1.0
    body_gravity = np.einsum("...ji,...j->...i", rotation, world_gravity)
    conditioning = np.zeros(state.position.shape[:-1] + (4,), dtype=float)
    conditioning[..., 0] = agility_alpha
    conditioning[..., 1] = cruise_speed_cap
    conditioning[..., 2] = target_agl
    conditioning[..., 3] = 0.0 if previous_action is None else previous_action[..., 0]
    return np.concatenate((body_position_error, body_velocity, body_gravity, state.angular_velocity,
                           np.asarray(integral_error, dtype=float), np.asarray(wind_estimate, dtype=float),
                           conditioning), axis=-1)


def neighbor_features(positions, velocities, top_k=6, decay_m=4.0):
    """Top-K relative neighbor features with smooth distance masking.

    Returns (B, N, K, 10): delta position (3), delta velocity (3), horizontal/vertical separation (2),
    distance (1), mask (1).
    """
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    delta_p = positions[..., None, :, :] - positions[..., :, None, :]
    delta_v = velocities[..., None, :, :] - velocities[..., :, None, :]
    distance = np.linalg.norm(delta_p, axis=-1)
    distance[..., np.arange(distance.shape[-1]), np.arange(distance.shape[-1])] = np.inf
    order = np.argsort(distance, axis=-1)[..., :top_k]
    gather = np.take_along_axis(distance, order, axis=-1)
    index = np.broadcast_to(order[..., None], order.shape + (3,))
    selected_p = np.take_along_axis(delta_p, index, axis=-2)
    selected_v = np.take_along_axis(delta_v, index, axis=-2)
    separation = np.stack((np.linalg.norm(selected_p[..., :2], axis=-1), selected_p[..., 2]), axis=-1)
    mask = np.exp(-gather / decay_m).astype(float)
    mask[~np.isfinite(gather)] = 0.0
    gather = np.where(np.isfinite(gather), gather, 0.0)
    return np.concatenate((selected_p, selected_v, separation, gather[..., None], mask[..., None]), axis=-1)
