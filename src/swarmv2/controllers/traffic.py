"""Track traffic from consecutive observations and follow bounded slot offsets."""
import numpy as np

from ..sim.torch_physics import CONTROL_DT_S
from .geometric_baseline import GeometricBaseline
from .mission_baseline import BYPASS_OFFSET_M, BYPASS_WIDTH_M

TRAFFIC_RANGE_M = 12.0
RANGE_FADE_M = 2.0
DISTANCE_SCALE_M = 6.0
CLEARANCE_SCALE_M = 3.0
MAX_OFFSET_M = 1.8
OFFSET_TIME_CONSTANT_S = 0.08
SIDE_TOLERANCE_M = 0.5
FEATURES = 3


class TrafficSensor:
    """Simulated range-limited tracks in the course frame, with motion from two observations."""

    def __init__(self):
        self.previous_centers = None
        self.previous_visible = None
        self.previous_side = None

    def observe(self, env):
        centers = env.terrain.sphere_centers(env.time_s)
        relative = centers - env.state.position[..., None, :]
        distance = np.linalg.norm(relative, axis=-1)
        visible = (distance < TRAFFIC_RANGE_M) & env.active[:, None, None]
        movement = np.zeros_like(centers)
        tracked = np.zeros_like(visible)
        side = np.zeros_like(distance)
        if self.previous_centers is not None:
            count = min(len(centers), len(self.previous_centers))
            movement[:count] = centers[:count] - self.previous_centers[:count]
            tracked[..., :count] = visible[..., :count] & self.previous_visible[..., :count]
            side[..., :count] = self.previous_side[..., :count]
        self.previous_centers = centers
        self.previous_visible = visible

        slot_error = env.slots[env.tick] - env.state.position
        slot_to_traffic = relative - slot_error[..., None, :]
        slot_distance = np.linalg.norm(slot_to_traffic[..., :2], axis=-1) / DISTANCE_SCALE_M
        speed = np.linalg.norm(movement[..., :2], axis=-1)
        along_route = np.abs(movement[..., 0]) / np.maximum(speed, 1e-9)
        # Keep the side chosen on first contact so a slot drifting across the route cannot flip it mid-pass.
        slot_velocity = env.slot_velocity[env.tick, :, None, :]
        closing = slot_velocity[..., 0] - movement[:, 0] / CONTROL_DT_S
        seconds = np.clip(slot_to_traffic[..., 0] / np.maximum(closing, 0.1), 0.0, 2.5)
        lateral_gap = slot_to_traffic[..., 1] - seconds * slot_velocity[..., 1]
        initial_side = np.where((lateral_gap > SIDE_TOLERANCE_M) & (along_route > 0.5), -1.0, 1.0)
        self.previous_side = np.where(tracked, np.where(side != 0.0, side, initial_side), 0.0)
        clearance = np.minimum(env.clearance, env.peer).clip(0.0, TRAFFIC_RANGE_M) / CLEARANCE_SCALE_M
        inputs = np.stack(np.broadcast_arrays(slot_distance, along_route, clearance[..., None]), axis=-1)
        fade = np.clip((TRAFFIC_RANGE_M - distance) / RANGE_FADE_M, 0.0, 1.0)
        weight = fade ** 2 * (3.0 - 2.0 * fade) * tracked
        return inputs[tracked].astype(np.float32), tracked, weight, self.previous_side


def teacher_offsets(inputs):
    """Choose a sidestep for oncoming motion and a climb for motion across the route."""
    distance = inputs[..., 0] * DISTANCE_SCALE_M
    along_route = inputs[..., 1]
    magnitude = BYPASS_OFFSET_M * np.exp(-0.5 * (distance / BYPASS_WIDTH_M) ** 2)
    return magnitude[..., None] * np.stack((along_route, 1.0 - along_route), axis=-1)


class TrafficFollower:
    """Convert the planner's lateral and vertical slot offsets to geometric flight commands."""

    def __init__(self, env, planner=teacher_offsets):
        self.planner = planner
        self.sensor = TrafficSensor()
        self.controller = GeometricBaseline(env.vehicle)
        self.offsets = np.zeros_like(env.state.position)

    def act(self, env):
        inputs, tracked, weight, side = self.sensor.observe(env)
        per_track = np.zeros((*tracked.shape, 2))
        if len(inputs):
            per_track[tracked] = self.planner(inputs).clip(0.0, MAX_OFFSET_M)
        per_track[..., 0] *= side
        desired = (per_track * weight[..., None]).sum(axis=-2).clip(-MAX_OFFSET_M, MAX_OFFSET_M)
        delta = np.zeros_like(self.offsets)
        delta[..., 1:] = (desired - self.offsets[..., 1:]) * (
            CONTROL_DT_S / (OFFSET_TIME_CONSTANT_S + CONTROL_DT_S))
        self.offsets += delta
        tick = env.tick
        return self.controller.act(env.state, env.slots[tick] + self.offsets,
                                   env.slot_velocity[tick] + delta / CONTROL_DT_S,
                                   wind=env.wind.at(env.state.position))
