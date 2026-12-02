"""Live viewer adapter for the same classical flights used by the validation suite."""
from dataclasses import replace

import numpy as np

from ..config import DemoConfig
from ..controllers.baseline_flight import BaselineFlight
from ..eval.metrics import tilt_deg
from ..geometry import minimum_pair_distance, raycast_heightfield, raycast_primitives
from .demo import RAY_DIRECTIONS_BODY, RAY_MAX_M
from .scene import make_frame, make_terrain, quat_rotate


class SimulationScene:
    """A reproducible cooperative course driven by the baseline and shared plant."""

    controller_label = "6-DoF PyTorch baseline"

    def __init__(self, config=None, seed=1000, terrain_kind="rolling", formation=None):
        self.config = config or DemoConfig()
        self.seed = int(seed)
        self.terrain_kind = terrain_kind
        if formation is None and self.config.formation != DemoConfig.formation:
            formation = self.config.formation
        self.flight = BaselineFlight(terrain_kind, [self.seed], self.config.drones, formation,
                                     self.config.formation_scale_m, self.config.target_agl_m,
                                     self.config.vehicle, self.config.wind)
        self.terrain_field = self.flight.terrains[0]
        self.formation = self.flight.formation
        radius = self.config.vehicle.radius_m
        self.min_terrain_clearance = float(self.terrain_field.clearance(self.state.position[0], radius).min())
        self.min_pair_distance = float(minimum_pair_distance(np.stack((self.state.position,) * 2))[0])
        self.decision = self.make_decision("The geometric baseline tracks the scripted course with wind feed-forward.")

    def restart(self, seed, drones, formation):
        return SimulationScene(replace(self.config, drones=drones), seed=seed,
                               terrain_kind=self.terrain_kind, formation=formation)

    def make_decision(self, thought):
        return {
            "index": 0, "time": 0.0, "region": self.terrain_kind, "clamped": [], "fault": None,
            "decision": {
                "thought": thought,
                "flight_mode": "STEADY", "agility_alpha": 0.0, "formation_preset": self.formation,
                "formation_scale_m": self.config.formation_scale_m, "verifier_status": "OK",
                "cruise_speed_cap_mps": 3.0, "target_agl_m": self.config.target_agl_m,
            },
        }

    @property
    def state(self):
        return self.flight.state

    @property
    def sim_time(self):
        return self.flight.time_s

    @property
    def collision(self):
        return self.min_terrain_clearance <= 0 or self.min_pair_distance <= 2 * self.config.vehicle.radius_m

    def _advance(self, time_s):
        tick = int((time_s + 1e-9) / self.flight.dt)
        radius = self.config.vehicle.radius_m
        while not self.flight.finished and self.flight.tick < tick:
            before = self.state.position
            begin = self.sim_time
            self.flight.advance()
            points = np.stack((before, self.state.position))
            clearance = self.terrain_field.swept_clearance(points[:, 0], [begin, self.sim_time], radius)
            self.min_terrain_clearance = min(self.min_terrain_clearance, float(clearance.min()))
            self.min_pair_distance = min(self.min_pair_distance, float(minimum_pair_distance(points)[0]))

    def _raycasts(self, positions, quaternions):
        directions = quat_rotate(quaternions[:, None, :], RAY_DIRECTIONS_BODY).reshape(-1, 3)
        origins = np.repeat(positions, len(RAY_DIRECTIONS_BODY), axis=0)
        prims = self.terrain_field.collision_primitives(self.sim_time)
        primitive_distance, primitive_end, primitive_index = raycast_primitives(
            prims, origins, directions, max_distance=RAY_MAX_M)
        ground_distance, ground_end = raycast_heightfield(
            self.terrain_field.sample, origins, directions, max_distance=RAY_MAX_M, step_m=0.5)
        records = []
        for index in range(len(origins)):
            if primitive_distance[index] <= ground_distance[index]:
                distance, end = primitive_distance[index], primitive_end[index]
                source = "obstacle" if primitive_index[index] >= 0 else "none"
            else:
                distance, end = ground_distance[index], ground_end[index]
                source = "terrain" if distance < RAY_MAX_M else "none"
            records.append({"origin": np.round(origins[index], 3).tolist(),
                            "end": np.round(end, 3).tolist(), "distance": round(float(distance), 3),
                            "hit": bool(distance < RAY_MAX_M), "source": source})
        return records

    def terrain(self):
        terrain = self.terrain_field
        regions = [{"name": self.terrain_kind, "x": [-terrain.size_m / 2, terrain.size_m / 2]}]
        return {**make_terrain(terrain.heights, terrain.size_m, terrain.fixed_obstacles, regions),
                "formation": self.formation}

    def trace(self, time_s=None, limit=None):
        return [self.decision]

    def _frame_context(self):
        tick = self.flight.tick
        return (self.flight.targets[tick, 0], self.flight.slots[tick, 0],
                self.flight.target_velocities[tick, 0], self.flight.wind()[0])

    def frame(self, time_s):
        self._advance(float(time_s))
        target, slots, velocity, wind = self._frame_context()
        positions = self.state.position[0]
        quaternions = self.state.quaternion[0]
        rays = self._raycasts(positions, quaternions)
        tilt = tilt_deg(quaternions)
        ground = self.terrain_field.sample(positions[:, 0], positions[:, 1])
        metrics = {
            "mean_tilt_deg": float(tilt.mean()), "max_tilt_deg": float(tilt.max()),
            "wind_speed_mps": float(np.linalg.norm(wind, axis=-1).mean()),
            "speed_mps": float(np.linalg.norm(self.state.velocity[0], axis=-1).mean()),
            "agl_m": float(np.mean(positions[:, 2] - ground)), "region": self.terrain_kind,
            "collision": self.collision, "finished": self.flight.finished,
            "slot_rmse_m": float(np.sqrt(np.mean(np.sum((positions - slots) ** 2, axis=-1)))),
            "raycast_hit_count": sum(ray["hit"] for ray in rays), "physics": self.controller_label,
            "min_terrain_clearance_m": self.min_terrain_clearance,
            "min_pair_center_distance_m": self.min_pair_distance,
        }
        dynamic_obstacles = self.terrain_field.obstacles(self.sim_time)[len(self.terrain_field.fixed_obstacles):]
        return make_frame(self.sim_time, positions, quaternions, slots, target, velocity, zip(positions[::2], wind[::2]),
                          dynamic_obstacles, self.decision, metrics, rays)
