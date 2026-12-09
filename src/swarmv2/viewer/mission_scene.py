"""Viewer scene: one SwarmMission world (pop-ups, leader manoeuvres, radio link) flown by a SwarmNet checkpoint behind
the shield, or by the geometric baseline; restarts the same seed when the episode ends."""
import numpy as np
import torch

from ..controllers import GeometricController
from ..eval import runners
from ..safety.vo_shield import VOShield
from ..train.mission import SwarmMission
from ..train.train_ppo import observe, to_ctbr, wind_estimate
from .live import LiveScene
from .scene import make_frame


class MissionScene(LiveScene):
    def __init__(self, drones=8, seed=100000, checkpoint=None, popups=1.0, leader=1.0, comms=(5, 0.25, 0.1, 0.1),
                 episode_s=30.0):
        self.seed, self.drones, self.checkpoint = int(seed), drones, checkpoint
        opts = {**runners.EPISODE, "episode_s": episode_s, "popups": popups, "leader": leader,
                "comms": comms, "comms_random": False}
        self.m = SwarmMission(1, drones, opts)
        self.env = self.m.env
        if checkpoint:
            self.model, self.estimator = runners._policy(str(checkpoint))
            self.shield = VOShield(backup=runners.shield_backup())
        else:
            self.ctrl, self.prev = GeometricController(1, drones), None
        self.crashes, self.episodes = 0, 0
        self._restart()
        axis = np.linspace(-32, 32, 7)
        self.wind_xy = torch.tensor([(x, y) for x in axis for y in axis], dtype=torch.float32)

    def _restart(self):
        self.obs = self.m.reset([self.seed])
        self.prev, self.clock, self.k = None, 0.0, 0

    @torch.no_grad()
    def _act(self):
        m = self.m
        if self.checkpoint:
            ctbr = to_ctbr(self.model.act(observe(m, self.obs, wind_estimate(self.estimator, m)), deterministic=True)[0])
            return self.shield(m.env.state, ctbr, m.env.terrain, self.obs["wind"], others=m.link.view())
        if self.k % runners.DIGEST_EVERY == 0:  # the baseline's gap rule, as in eval.runners
            m.set_formation(0, *runners.fit_formation(runners._route_width(m, m.env.radius), *m.home[0], self.drones))
            if self.k == 0:
                m.offsets[0] = m.goal_offsets[0]
                m._update_targets()
                m._spawn(torch.ones(1, dtype=torch.bool))
                self.obs = m.env.observe()
        yaw = torch.atan2(m.heading[:, 1], m.heading[:, 0])[:, None].expand(1, self.drones)
        v_d = m.target_v if self.prev is None else (m.slot - self.prev) / m.env.dt
        self.prev = m.slot.clone()
        return self.ctrl(m.env.state, m.slot, v_d, yaw)

    def _advance(self, time_s, max_steps=50):
        for _ in range(max_steps):
            if self.clock + self.env.dt > time_s:
                break
            self.obs, hit, done = self.m.step(self._act())
            self.clock += self.env.dt
            self.k += 1
            if bool(done[0]):
                self.episodes += 1
                self.crashes += int(not bool(self.m.timed_out[0]))
                base = self.clock
                self._restart()
                self.clock = base

    def frame(self, time_s):
        self._advance(time_s)
        env, m = self.env, self.m
        s = env.state
        p = s.p[0]
        ground = env.terrain.height(self.wind_xy[None])[0]
        points = torch.cat((self.wind_xy, (ground + 4.5)[:, None]), -1)
        wind = (env.wind.mean + env.wind.gust[0, 0]).expand(len(points), 3)
        tilt = torch.rad2deg(torch.arccos((1 - 2 * (s.q[0, :, 1] ** 2 + s.q[0, :, 2] ** 2)).clamp(-1, 1)))
        obstacles = [{"kind": "sphere", "p": sph[:3], "radius": sph[3]}
                     for sph, on in zip(env.terrain.sph[0].tolist(), env.terrain.sph_mask[0].tolist()) if on]
        rmse = float((m.slot - s.p).norm(dim=-1).pow(2).mean().sqrt())
        metrics = {"pilot": "policy + shield" if self.checkpoint else "geometric baseline",
                   "episode_t_s": round(float(m.t[0]), 1), "episodes": self.episodes, "crashes": self.crashes,
                   "slot_rmse_m": round(rmse, 2), "leader_speed_mps": round(float(m.vel[0]), 2),
                   "min_clearance_m": round(float(env.clearance.min()) - env.radius, 2),
                   "mean_tilt_deg": round(float(tilt.mean()), 2), "region": env.terrain.families[0],
                   "shield_rate": round(self.shield.stats()["intervention_rate"], 3) if self.checkpoint else None}
        target = m.slot[0].mean(0)
        return make_frame(self.clock, p.numpy(), s.q[0].numpy(), m.slot[0].numpy(), target.numpy(),
                          m.target_v[0, 0].numpy(), zip(points.numpy(), wind.numpy()), obstacles, None, metrics)
