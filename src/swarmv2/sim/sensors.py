"""Local terrain patches and spherical range sensors for decentralized policies."""
import math

import numpy as np

from ..geometry import raycast_heightfield, raycast_primitives


def yaw_from_quaternion(quaternion):
    q = np.asarray(quaternion, dtype=float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def height_patch(terrain, positions, quaternions=None, spacing_m=0.8, size=9):
    """Heading-aligned local elevation patches with shape (B, N, 1, size, size)."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3:
        raise ValueError("positions must have shape (B, N, 3)")
    yaw = yaw_from_quaternion(quaternions) if quaternions is not None else np.zeros(positions.shape[:2])
    half = (size - 1) / 2
    offsets = np.arange(-half, half + 1) * spacing_m
    local_x, local_y = np.meshgrid(offsets, offsets)
    cos, sin = np.cos(yaw), np.sin(yaw)
    world_x = positions[..., 0, None, None] + cos[..., None, None] * local_x - sin[..., None, None] * local_y
    world_y = positions[..., 1, None, None] + sin[..., None, None] * local_x + cos[..., None, None] * local_y
    return terrain.sample(world_x, world_y)[..., None, :, :]


def spherical_ray_directions(azimuth_count=16, elevation_count=5, min_elevation_deg=-60,
                             max_elevation_deg=30):
    azimuth = np.linspace(0, 2 * math.pi, azimuth_count, endpoint=False)
    elevation = np.radians(np.linspace(min_elevation_deg, max_elevation_deg, elevation_count))
    az, el = np.meshgrid(azimuth, elevation)
    return np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1).reshape(-1, 3)


def spherical_range_sensor(terrain, positions, yaw=None, max_distance=12.0, time_s=0.0,
                           directions=None, drone_radius=0.18):
    """Batched spherical raycast clearances with shape (B, N, 80)."""
    positions = np.asarray(positions, dtype=float)
    batch, drones = positions.shape[:2]
    directions = spherical_ray_directions() if directions is None else np.asarray(directions, dtype=float)
    yaw = np.zeros((batch, drones)) if yaw is None else np.asarray(yaw, dtype=float)
    cos, sin = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    rotated_x = cos * directions[None, None, :, 0] - sin * directions[None, None, :, 1]
    rotated_y = sin * directions[None, None, :, 0] + cos * directions[None, None, :, 1]
    rays = np.stack((rotated_x, rotated_y,
                     np.broadcast_to(directions[None, None, :, 2], (batch, drones, len(directions)))), axis=-1)
    origins = np.repeat(positions.reshape(-1, 3), len(directions), axis=0)
    flat_rays = rays.reshape(-1, 3)
    prims = terrain.collision_primitives(time_s)
    if prims:
        primitive_distance, _, _ = raycast_primitives(prims, origins, flat_rays, max_distance=max_distance)
    else:
        primitive_distance = np.full(len(origins), max_distance)
    ground_distance, _ = raycast_heightfield(terrain.sample, origins, flat_rays, max_distance=max_distance,
                                             step_m=0.4)
    distance = np.minimum(primitive_distance, ground_distance)
    clearance = np.where(distance < max_distance, np.maximum(distance - drone_radius, 0.0), max_distance)
    return clearance.reshape(batch, drones, -1)


def observe(terrain, state, time_s=0.0):
    """Sensor bundle consumed by the policy and the safety shield."""
    patch = height_patch(terrain, state.position, state.quaternion)
    ranges = spherical_range_sensor(terrain, state.position, yaw_from_quaternion(state.quaternion),
                                    time_s=time_s)
    return {"height_patch": patch, "ray_clearances": ranges,
            "agl": state.position[..., 2] - terrain.sample(state.position[..., 0], state.position[..., 1])}
