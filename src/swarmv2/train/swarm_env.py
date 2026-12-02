"""Batched cooperative swarm environment used by Beta-PPO and evaluation."""
from dataclasses import dataclass
import math

import numpy as np

from ..config import VehicleConfig
from ..policy.features import ego_features, neighbor_features
from ..policy.formation import formation_offsets, rotate_offsets
from ..sim.aerodynamics import WindField, downwash_force
from ..sim.physics import SwarmState, step
from ..sim.sensors import observe
from ..sim.terrain import TERRAIN_KINDS, make_terrain
from ..types import ModeDirective


@dataclass
class SwarmEnvConfig:
    worlds: int = 64
    drones: int = 8
    terrain_kind: str = "rolling"
    seed: int = 0
    duration_s: float = 30.0
    dt: float = 0.02
    target_agl_m: float = 3.0
    formation_scale_m: float = 1.6
    wind_mean_mps: tuple = (3.0, 1.0, 0.0)
    wind_gust_sigma_mps: float = 1.0
    downwash: bool = True
    dropout: float = 0.0
    ray_sensors: bool = True
    clearance_normals: bool = False

    def __post_init__(self):
        if self.terrain_kind not in TERRAIN_KINDS:
            raise ValueError(f"terrain_kind must be one of {TERRAIN_KINDS}")


class SwarmEnv:
    """Cooperative slot-tracking environment with no evader or adversarial process."""

    def __init__(self, config=None, vehicle=None):
        self.config = config or SwarmEnvConfig()
        self.vehicle = vehicle or VehicleConfig()
        self.terrain = make_terrain(self.config.terrain_kind, seed=self.config.seed)
        self.wind = WindField(mean=self.config.wind_mean_mps, sigma=self.config.wind_gust_sigma_mps,
                              seed=self.config.seed + 17, worlds=self.config.worlds)
        self.rng = np.random.default_rng(self.config.seed + 991)
        self.state = None
        self.mode = ModeDirective("Cooperative slot tracking.", "STEADY", 0.25, "DIAMOND",
                                  self.config.formation_scale_m, 3.0, self.config.target_agl_m,
                                  verifier_status="OK")
        self.step_count = 0
        self.previous_action = None
        self.reset()

    def reset(self):
        worlds, drones = self.config.worlds, self.config.drones
        self.step_count = 0
        target = self._target(0.0)
        slots = self._slots(0.0, target)
        self.state = SwarmState.hover(worlds, drones, altitude=1.0)
        self.state.position[:] = slots[None, :, :]
        ground = self.terrain.sample(self.state.position[..., 0], self.state.position[..., 1])
        self.state.position[..., 2] = np.maximum(self.state.position[..., 2], ground + 2.0)
        self.previous_action = np.zeros((worlds, drones, 4), dtype=float)
        self.previous_action[..., 0] = self.vehicle.mass_kg * 9.81 / self.vehicle.max_total_thrust_n
        return self.observations()

    def _target(self, time_s):
        phase = np.arange(self.config.worlds) * (2 * math.pi / max(self.config.worlds, 1))
        x = 25.0 * np.sin(0.06 * time_s + phase)
        y = 8.0 * np.sin(0.11 * time_s + 0.5 * phase)
        z = self.terrain.sample(x, y) + self.mode.target_agl_m
        return np.stack((x, y, z), axis=-1)

    def _target_velocity(self, time_s):
        epsilon = 0.05
        return (self._target(time_s + epsilon) - self._target(time_s - epsilon)) / (2 * epsilon)

    def _slots(self, time_s, target):
        velocity = self._target_velocity(time_s)
        yaw = np.arctan2(velocity[:, 1], velocity[:, 0])
        offsets = formation_offsets(self.mode.formation_preset, self.config.drones, self.mode.formation_scale_m)
        rotated = rotate_offsets(offsets[None].repeat(self.config.worlds, axis=0), yaw)
        slots = target[:, None, :] + rotated
        slots[..., 2] = np.maximum(slots[..., 2], self.terrain.sample(slots[..., 0], slots[..., 1]) + 1.5)
        return slots

    def observations(self):
        target = self._target(self.step_count * self.config.dt)
        slots = self._slots(self.step_count * self.config.dt, target)
        wind_estimate = self.wind.at(self.state.position)
        integral = np.zeros_like(self.state.position)
        ego = ego_features(self.state, slots, self._target_velocity(self.step_count * self.config.dt)[:, None, :],
                           wind_estimate, integral, self.mode.agility_alpha, self.mode.cruise_speed_cap_mps,
                           self.mode.target_agl_m, self.previous_action)
        neighbors = neighbor_features(self.state.position, self.state.velocity, top_k=6)
        if self.config.ray_sensors:
            sensors = observe(self.terrain, self.state, self.step_count * self.config.dt)
        else:
            ground = self.terrain.sample(self.state.position[..., 0], self.state.position[..., 1])
            sensors = {"height_patch": np.zeros(self.state.shape + (1, 9, 9), dtype=np.float32),
                       "ray_clearances": np.full(self.state.shape + (80,), 12.0, dtype=np.float32),
                       "agl": self.state.position[..., 2] - ground}
        if self.config.dropout > 0.0:
            mask = self.rng.random(sensors["ray_clearances"].shape) >= self.config.dropout
            sensors["ray_clearances"] = sensors["ray_clearances"] * mask
        clearance = self.terrain.clearance(self.state.position.reshape(-1, 3), radius=self.vehicle.radius_m,
                                           time_s=self.step_count * self.config.dt).reshape(self.state.shape)
        normal = (self.terrain.clearance_normal(self.state.position, radius=self.vehicle.radius_m,
                                                time_s=self.step_count * self.config.dt)
                  if self.config.clearance_normals else np.zeros_like(self.state.position))
        formation_rmse = np.sqrt(np.mean((self.state.position - slots) ** 2, axis=(1, 2)))[:, None]
        privileged = np.concatenate((self.state.position.mean(axis=1), self.state.velocity.mean(axis=1),
                                     clearance.min(axis=1)[..., None], formation_rmse), axis=-1)
        privileged = np.broadcast_to(privileged[:, None, :], (self.config.worlds, self.config.drones, 8))
        return {"ego": ego.astype(np.float32), "neighbors": neighbors.astype(np.float32),
                "height_patch": sensors["height_patch"].astype(np.float32),
                "ray_clearances": sensors["ray_clearances"].astype(np.float32),
                "privileged": privileged.astype(np.float32), "slots": slots, "target": target,
                "clearance": clearance, "clearance_normal": normal}

    def step_actions(self, action):
        target = self._target(self.step_count * self.config.dt)
        slots = self._slots(self.step_count * self.config.dt, target)
        target_velocity = self._target_velocity(self.step_count * self.config.dt)[:, None, :]
        wind = self.wind.at(self.state.position)
        previous = self.state.copy()
        self.state = step(self.state, action, wind=wind, vehicle=self.vehicle, dt=self.config.dt,
                          substeps=5, downwash=self.config.downwash)
        self.wind.step(self.config.dt)
        self.step_count += 1
        clearance = self.terrain.clearance(self.state.position.reshape(-1, 3), radius=self.vehicle.radius_m,
                                           time_s=self.step_count * self.config.dt).reshape(self.state.shape)
        track = np.linalg.norm(self.state.position - slots, axis=-1)
        velocity_error = np.linalg.norm(self.state.velocity - target_velocity, axis=-1)
        action_delta = np.linalg.norm(action - self.previous_action, axis=-1)
        horizontal_clearance = np.maximum(clearance, 0.0)
        closing = np.maximum(-self.state.velocity[..., 2], 0.0)
        risk = np.where(clearance < 1.2, -(1.2 - horizontal_clearance) ** 2 * (1 + closing), 0.0)
        stability = -(np.sum(self.state.angular_velocity ** 2, axis=-1) + 0.8 * velocity_error ** 2)
        downwash = -0.05 * np.maximum(-downwash_force(self.state.position)[..., 2], 0.0)
        progress = np.linalg.norm(previous.position - target[:, None, :], axis=-1) - track
        reward = (1.0 * progress - 1.6 * np.sqrt(track ** 2 + 0.05) - 0.08 * action_delta
                  + 0.08 * stability + risk + downwash)
        failed = (clearance < 0.0) | ~np.isfinite(self.state.position).all(axis=-1)
        timeout = self.step_count * self.config.dt >= self.config.duration_s
        done = failed | timeout
        self.previous_action = np.asarray(action, dtype=float)
        info = {"failure": failed, "timeout": timeout, "clearance": clearance, "track": track,
                "reward": reward}
        return self.observations(), reward.astype(np.float32), done, info
