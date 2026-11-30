"""Batched swarm environment over (n_worlds, n_drones): owns state, wind, terrain, aero hooks and sensors.

step(action) advances one 50 Hz control step (sim.substeps physics steps) with CTBR actions (W, D, 4) and returns
(obs, collided, done): obs is a raw dict for now, collided (W, D) marks drones whose clearance to terrain,
primitives or a neighbour is below the collision radius, and done (W,) ends a world on any collision,
non-finite or out-of-arena drone, or the episode time limit. There is no auto-reset; call reset(seeds).
"""
import math

import numpy as np
import torch

from swarmv2.config import AeroConfig, SensorConfig, SimConfig, TerrainConfig, VehicleConfig
from swarmv2.sim import physics, sensors
from swarmv2.sim.aerodynamics import WindField, make_hooks
from swarmv2.sim.terrain import make_terrain


def grid_offsets(n_drones, spacing):
    side = math.ceil(math.sqrt(n_drones))
    k = np.arange(n_drones)
    xy = np.stack((k // side, k % side), -1) - (side - 1) / 2
    return np.concatenate((xy * spacing, np.zeros((n_drones, 1))), -1)


class SwarmEnv:
    def __init__(self, n_worlds, n_drones, family="rolling", device="cpu", dtype=torch.float32,
                 vehicle=VehicleConfig(), sim=SimConfig(), aero=AeroConfig(), sensor=SensorConfig(),
                 terrain_cfg=None, wind_mean=(0.0, 0.0, 0.0), episode_s=20.0, spawn_agl_m=3.0,
                 spawn_spacing_m=1.5, downwash=True, with_sensors=True):
        if torch.device(device).type == "cpu":
            torch.set_flush_denormal(True)  # zero-thrust motors otherwise create denormals (about 5x slower steps)
        self.n_worlds, self.n_drones, self.family = n_worlds, n_drones, family
        self.device, self.dtype = torch.device(device), dtype
        self.vehicle, self.sim, self.aero, self.sensor = vehicle, sim, aero, sensor
        self.terrain_cfg = terrain_cfg or TerrainConfig()
        self.wind_mean, self.episode_s = wind_mean, episode_s
        self.spawn_agl_m, self.downwash, self.with_sensors = spawn_agl_m, downwash, with_sensors
        self.dt = 1.0 / sim.control_hz
        self.radius = vehicle.collision_radius_m
        self.offsets = torch.as_tensor(grid_offsets(n_drones, spawn_spacing_m), device=self.device, dtype=dtype)
        self.state = self.terrain = self.wind = None

    def reset(self, seeds):
        """seeds: an int (worlds get seed, seed + 1, ...) or one seed per world. Same seeds, same episode."""
        if isinstance(seeds, (int, np.integer)):
            seeds = list(range(int(seeds), int(seeds) + self.n_worlds))
        seeds = [int(s) for s in seeds]
        if len(seeds) != self.n_worlds:
            raise ValueError(f"need {self.n_worlds} seeds, got {len(seeds)}")
        self.seeds = seeds
        self.terrain = make_terrain(self.family, seeds, self.device, self.terrain_cfg, self.dtype)
        self.wind = WindField(self.n_worlds, self.n_drones, self.wind_mean, self.aero,
                              lambda p: self.terrain.height(p[..., :2]), self.device, self.dtype, seed=seeds[0])
        p = self.offsets.expand(self.n_worlds, -1, -1).clone()
        p[..., 2] = self.terrain.height(p[..., :2]) + self.spawn_agl_m
        self.state = physics.hover_state(self.n_worlds, self.n_drones, self.vehicle, self.device, self.dtype, p)
        self.target_p, self.target_v = p.clone(), torch.zeros_like(p)
        self.target_yaw = torch.zeros(self.n_worlds, self.n_drones, device=self.device, dtype=self.dtype)
        self.t, self.steps = 0.0, 0
        self.collided = torch.zeros(self.n_worlds, self.n_drones, dtype=torch.bool, device=self.device)
        self._update_clearance()
        return self.observe()

    def set_target(self, p, v=None, yaw=None):
        self.target_p = torch.as_tensor(p, device=self.device, dtype=self.dtype).expand_as(self.target_p).clone()
        if v is not None:
            self.target_v = torch.as_tensor(v, device=self.device, dtype=self.dtype).expand_as(self.target_v).clone()
        if yaw is not None:
            self.target_yaw = torch.as_tensor(yaw, device=self.device, dtype=self.dtype).expand_as(self.target_yaw).clone()

    def _update_clearance(self):
        """Distance from each drone centre to the nearest terrain surface, primitive or neighbour centre minus
        one radius (so clearance < radius means the collision spheres touch)."""
        p = self.state.p
        terrain_clear, self.obstacle_dir = self.terrain.clearance(p)
        pair = torch.cdist(p, p) + torch.eye(self.n_drones, device=self.device, dtype=self.dtype) * 1e9
        self.clearance = torch.minimum(terrain_clear, pair.min(-1).values - self.radius)
        return self.clearance

    def step(self, action):
        # Wind is sampled once per control step (it only varies with AGL inside the 20 ms hold).
        hooks = make_hooks(self.vehicle, self.aero, self.wind.sample(self.state.p), self.downwash)
        self.state = physics.step(self.state, action, self.vehicle, self.sim, **hooks)
        self.wind.step(self.dt)
        self.terrain.step(self.dt)
        self.t += self.dt
        self.steps += 1
        p = self.state.p
        self.collided = self._update_clearance() < self.radius
        finite = torch.isfinite(p).all(-1) & torch.isfinite(self.state.q).all(-1)
        inside = (p[..., :2].abs() <= self.terrain.half + 10.0).all(-1) & (p[..., 2] < 100.0)
        done = (self.collided | ~finite | ~inside).any(-1) | (self.t >= self.episode_s - 1e-9)
        return self.observe(), self.collided, done

    def observe(self):
        s = self.state
        obs = {"p": s.p, "v": s.v, "q": s.q, "omega": s.omega, "thrust": s.thrust,
               "wind": self.wind.sample(s.p), "target_p": self.target_p, "target_v": self.target_v,
               "target_yaw": self.target_yaw, "clearance": self.clearance}
        if self.with_sensors:
            yaw = sensors.yaw_from_quat(s.q)
            obs["height_patch"] = sensors.height_patch(self.terrain, s.p, yaw, self.sensor)
            obs["rays"] = sensors.raycast(self.terrain, s.p, yaw, self.sensor)
        return obs
