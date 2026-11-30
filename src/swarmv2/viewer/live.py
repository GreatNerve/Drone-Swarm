"""Live scene for the viewer: one SwarmEnv world flown by the geometric baseline, stepped to the viewer clock."""
import math

import numpy as np
import torch

from ..config import DemoConfig
from ..controllers import GeometricController
from ..sim.env import SwarmEnv
from .demo import formation_offsets
from .scene import make_frame, make_terrain

AGL_M, SPEED_MPS, ORBIT_M = 3.0, 1.5, 18.0


class LiveScene:
    def __init__(self, config=None, seed=1000, family="rolling", wind_mean=(5.0, 1.0, 0.0)):
        self.config = config or DemoConfig()
        self.seed = int(seed)
        self.env = SwarmEnv(1, self.config.drones, family, wind_mean=wind_mean, episode_s=1e9, with_sensors=False)
        self.env.reset([self.seed])
        self.ctrl = GeometricController(1, self.config.drones)
        self.offsets = torch.as_tensor(formation_offsets(self.config.formation, self.config.drones,
                                                         self.config.formation_scale_m), dtype=torch.float32)
        axis = np.linspace(-32, 32, 7)
        self.wind_xy = torch.tensor([(x, y) for x in axis for y in axis], dtype=torch.float32)

    def _target(self, t):
        rate = SPEED_MPS / ORBIT_M
        phase = rate * t
        centre = torch.tensor([ORBIT_M * math.sin(phase), ORBIT_M * (1 - math.cos(phase)), 0.0])
        velocity = torch.tensor([SPEED_MPS * math.cos(phase), SPEED_MPS * math.sin(phase), 0.0])
        yaw = math.atan2(velocity[1], velocity[0])
        c, s = math.cos(yaw), math.sin(yaw)
        rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        slots = centre + self.offsets @ rot.T
        return centre, slots, velocity, yaw

    def _advance(self, time_s, max_steps=50):
        env = self.env
        for _ in range(max_steps):
            if env.t + env.dt > time_s:
                break
            _, slots, velocity, yaw = self._target(env.t)
            p_d = slots[None]
            v_d = velocity.expand_as(p_d).clone()
            yaw_d = torch.full((1, self.config.drones), yaw)
            p_d, v_d = self.ctrl.agl_target(env.terrain, p_d, v_d, env.state.p, AGL_M)
            env.set_target(p_d, v_d, yaw_d)
            env.step(self.ctrl(env.state, p_d, v_d, yaw_d))

    def terrain(self):
        t = self.env.terrain
        obstacles = [{"kind": "pillar", "x": float(c[0]), "y": float(c[1]), "base": float(c[2]),
                      "height": float(c[3] - c[2]), "radius": float(c[4])}
                     for c, m in zip(t.cyl[0].tolist(), t.cyl_mask[0].tolist()) if m]
        obstacles += [{"kind": "box", "x": b[0], "y": b[1], "base": b[2] - b[5], "sx": 2 * b[3], "sy": 2 * b[4],
                       "sz": 2 * b[5], "yaw": b[6]} for b, m in zip(t.box[0].tolist(), t.box_mask[0].tolist()) if m]
        return make_terrain(t.heights[0].numpy(), t.size_m, obstacles)

    def trace(self, time_s, limit=None):
        return []

    def frame(self, time_s):
        self._advance(time_s)
        env = self.env
        s = env.state
        _, _, velocity, _ = self._target(env.t)
        p = s.p[0]
        ground = env.terrain.height(self.wind_xy[None])[0]
        points = torch.cat((self.wind_xy, (ground + 4.5)[:, None]), -1)
        wind = (env.wind.mean + env.wind.gust[0, 0]).expand(len(points), 3)  # grid points: no per-drone turbulence
        tilt = torch.rad2deg(torch.arccos((1 - 2 * (s.q[0, :, 1] ** 2 + s.q[0, :, 2] ** 2)).clamp(-1, 1)))
        agl = p[:, 2] - env.terrain.height(p[None, :, :2])[0]
        obstacles = [{"kind": "sphere", "p": sph[:3], "radius": sph[3]}
                     for sph, m in zip(env.terrain.sph[0].tolist(), env.terrain.sph_mask[0].tolist()) if m]
        target = env.target_p[0].mean(0)
        metrics = {"mean_tilt_deg": round(float(tilt.mean()), 2), "max_tilt_deg": round(float(tilt.max()), 2),
                   "wind_speed_mps": round(float(env.wind.sample(p[None]).norm(dim=-1).mean()), 2),
                   "speed_mps": round(float(s.v[0].norm(dim=-1).mean()), 2), "agl_m": round(float(agl.mean()), 2),
                   "region": env.terrain.families[0], "collisions": int(env.collided.sum()),
                   "physics": "live SwarmEnv + geometric baseline"}
        return make_frame(env.t, p.numpy(), s.q[0].numpy(), env.target_p[0].numpy(), target.numpy(),
                          velocity.numpy(), zip(points.numpy(), wind.numpy()), obstacles, None, metrics)
