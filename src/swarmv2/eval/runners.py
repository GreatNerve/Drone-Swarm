"""Phase 5 episode runners (seed -> eval.metrics episode dict) on SwarmEnv + the slot mission: the classical geometric
baseline (with Layer 3's gap rule: shrink its formation, or fly a column, where the route's clearance is short), and the
swarm policy with wind estimator, shield (geometric backup) and Layer 3 planner (heuristic backend, sync mode) toggled
per ablation; without the planner the swarm policy keeps a fixed formation. PolicyPilot flies a checkpoint outside
SwarmEnv (the Phase 4 gate loop).
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..controllers.geometric_baseline import GeometricController, shield_backup
from ..policy.observations import conditioning, update_integral
from ..policy.wind_estimator import WindHistory, step_features, true_body_wind
from ..reasoning.digest import PROBE_AHEAD_M, build_digest
from ..reasoning.heuristic_fallback import fit_formation
from ..reasoning.planner import AsyncPlanner
from ..safety.vo_shield import VOShield
from ..sim import sensors
from ..train.mission import SwarmMission
from ..train.train_ppo import NEAR_OBSTACLE_M, load_policy, observe, policy_inputs, to_ctbr, wind_estimate
from .metrics import RecoveryTracker, reasoning_transitions, tilt_jitter_deg, wind_tracking_error

DEFAULT_CHECKPOINT = Path("models/v2/curriculum/stage4/best.pt")
EPISODE = {"family": "mixed", "wind_mps": (0.0, 8.0), "formations": ("DIAMOND", "COLUMN", "LINE")}
DRONES = 8
DIGEST_EVERY = 25  # control steps between Layer 3 digests (0.5 s)
GAP_AHEAD_M = 12.0  # the baseline's gap rule checks the route from its rear slot to this far ahead of the target


@lru_cache(maxsize=4)
def _policy(checkpoint):
    path = Path(checkpoint)
    if not path.exists():
        raise RuntimeError(f"no swarm policy checkpoint at {path}: train one (make v2-train) or pass --checkpoint")
    model, estimator, _ = load_policy(path)
    return model, estimator


@lru_cache(maxsize=2)
def _int8_actor(checkpoint):
    from ..deploy.quantize import Actor, collect, quantize
    from ..seeds import VALIDATION
    model, calib = collect(checkpoint, list(VALIDATION)[:4], 250)
    return quantize(Actor(model).eval(), calib)


def _route_width(m, radius):
    """Free width for a formation centred on world 0's route: twice the smallest route clearance (minus the collision
    radius) between the rearmost slot and GAP_AHEAD_M ahead of the target."""
    rear = float(torch.cat((m.offsets[0, :, 0], m.goal_offsets[0, :, 0])).min().clamp(max=0.0)) - 1.0
    ahead = torch.arange(rear, GAP_AHEAD_M + 0.01, 0.5)
    s = (m.s[0] + m.dir[0] * ahead).view(1, -1).expand(m.n_worlds, -1)
    return 2.0 * (float(m.env.terrain.route_at(s)[0, :, 3].min()) - radius)


def _episode(seed, pilot, drones, episode_s, planner=None, shield=None, estimator=None, gap_fit=False, comms=None,
             popups=0.0, leader=0.0):
    m = SwarmMission(1, drones, {**EPISODE, "episode_s": episode_s, "popups": popups, "leader": leader,
                                 **({"comms": comms, "comms_random": False} if comms else {})})
    obs = m.reset([seed])
    radius = m.env.radius
    tracker = RecoveryTracker(1)
    quats, steady, rmse_sq, wind_est, wind_true = [], [], [], [], []
    min_clear, collided, crashed, digest, heading = math.inf, False, False, None, None
    steps = int(round(episode_s / m.env.dt))
    for k in range(steps):
        t = k * m.env.dt
        if gap_fit and k % DIGEST_EVERY == 0:
            m.set_formation(0, *fit_formation(_route_width(m, radius), *m.home[0], drones))
            if k == 0:  # launch already in the fitted formation
                m.offsets[0] = m.goal_offsets[0]
                m._update_targets()
                m._spawn(torch.ones(1, dtype=torch.bool))
                obs = m.env.observe()
        if planner is not None and k % DIGEST_EVERY == 0:
            rmse = float((m.slot - m.env.state.p).norm(dim=-1).pow(2).mean().sqrt())
            lead = torch.cat((m.route_ahead(0, [6.0])[0], m.slot[0, :, 2].mean().view(1)))
            digest = build_digest(m.env.state, m.env.terrain, 0, lead, m.target_v[0, 0],
                                  m.env.wind.mean[0] + m.env.wind.gust[0, 0], rmse, t, heading,
                                  path=m.route_ahead(0, PROBE_AHEAD_M))
        if planner is not None:
            signals = {"width_ahead_m": min(digest["terrain"]["width_ahead_m"][:2]),
                       "wind_speed_mps": digest["wind"]["speed_mps"],
                       "heading_change_deg": digest["target"]["heading_change_deg"],
                       "slot_rmse_m": digest["swarm"]["slot_rmse_m"]}
            before = planner.stats["requests"]
            m.apply_directive(0, planner.update(t, dict(digest), signals))
            if planner.stats["requests"] != before:
                heading = digest["target"]["heading_deg"]
        ctbr = pilot(m, obs)
        if shield is not None:
            ctbr = shield(m.env.state, ctbr, m.env.terrain, obs["wind"], others=m.link.view())
        if estimator is not None:
            wind_est.append(wind_estimate(estimator, m)[0].numpy())
            wind_true.append(true_body_wind(m.env.state.q, obs["wind"])[0].numpy())
        obs, hit, done = m.step(ctbr)
        s = m.env.state
        rmse = float((m.slot - s.p).norm(dim=-1).pow(2).mean().sqrt())
        near = bool((obs["rays"].flatten(2).amin(-1) * m.env.sensor.max_range_m < NEAR_OBSTACLE_M).any())
        tracker.update(t, [near], [rmse], [True])
        quats.append(s.q[0].numpy().copy())
        steady.append(float(m.alpha[0]) < 0.5)
        rmse_sq.append(rmse ** 2)
        min_clear = min(min_clear, float(obs["clearance"].min()) - radius)
        collided |= bool(hit.any())
        if bool(done[0]):
            crashed = not bool(m.timed_out[0])
            break
    events = [{"name": "obstacle", "recovery_s": None if math.isinf(x) else x}
              for x in tracker.finish((k + 1) * m.env.dt)[0]]
    return {"drones": drones, "duration_s": round((k + 1) * m.env.dt, 3),
            "failure": "collision" if collided else ("crash" if crashed else None), "collision": collided,
            "min_clearance_m": min_clear, "slot_rmse_m": float(np.sqrt(np.mean(rmse_sq))), "events": events,
            "tilt_jitter_deg": tilt_jitter_deg(np.stack(quats), steady) if len(quats) > 1 else None,
            "wind_tracking_error_mps": wind_tracking_error(wind_est, wind_true) if wind_est else None,
            "reasoning_transitions": (reasoning_transitions([h["directive"] for h in planner.history])["total"]
                                      if planner is not None else 0),
            "shield_share": shield.stats()["intervention_rate"] if shield is not None else None}


def classical_episode(seed, drones=DRONES, episode_s=20.0, comms=None, popups=0.0, leader=0.0):
    ctrl = GeometricController(1, drones)

    prev = {}

    def pilot(m, obs):  # feed-forward is the slots' own velocity (route motion plus formation changes)
        yaw = torch.atan2(m.heading[:, 1], m.heading[:, 0])[:, None].expand(1, drones)
        v_d = m.target_v if "slot" not in prev else (m.slot - prev["slot"]) / m.env.dt
        prev["slot"] = m.slot.clone()
        return ctrl(m.env.state, m.slot, v_d, yaw)

    return _episode(seed, pilot, drones, episode_s, gap_fit=True, comms=comms, popups=popups, leader=leader)


@torch.no_grad()
def swarm_episode(seed, wind_estimator=True, shield=True, reasoning=True, checkpoint=DEFAULT_CHECKPOINT,
                  drones=DRONES, episode_s=20.0, comms=None, int8=False, popups=0.0, leader=0.0):
    model, estimator = _policy(str(checkpoint))
    estimator = estimator if wind_estimator else None
    actor = _int8_actor(str(checkpoint)) if int8 else (lambda x: model.act(x, deterministic=True)[0])

    def pilot(m, obs):
        return to_ctbr(actor(observe(m, obs, wind_estimate(estimator, m))))

    return _episode(seed, pilot, drones, episode_s,
                    planner=AsyncPlanner(sync=True) if reasoning else None,
                    shield=VOShield(backup=shield_backup()) if shield else None, estimator=estimator, comms=comms,
                    popups=popups, leader=leader)


class PolicyPilot:
    """Flies a SwarmNet checkpoint in a loop that is not SwarmEnv: keeps its own slot integral and wind history and
    computes the egocentric sensors itself. Call (state, terrain, slot (W, D, 3), alpha (W,), agl (W,)) -> CTBR."""

    def __init__(self, checkpoint, n_worlds, n_drones, wind_estimator=True, dt=0.02):
        self.model, estimator = _policy(str(checkpoint))
        self.estimator = estimator if wind_estimator else None
        self.dt, self.prev = dt, None
        self.integral = torch.zeros(n_worlds, n_drones, 3)
        self.history = WindHistory((n_worlds, n_drones), estimator.cfg.window)

    @torch.no_grad()
    def __call__(self, state, terrain, slot, alpha, agl):
        if self.prev is not None:
            self.history.push(step_features(state.q, state.v, *self.prev))
        shape = slot.shape[:2]
        alpha, agl = alpha[:, None].expand(shape), agl[:, None].expand(shape)
        self.integral = update_integral(self.integral, slot - state.p, alpha, self.dt)
        wind = self.estimator(self.history.buffer) if self.estimator is not None else torch.zeros_like(state.v)
        yaw = sensors.yaw_from_quat(state.q)
        x = policy_inputs(state, slot, self.integral, wind, conditioning(alpha, agl, torch.ones_like(alpha)),
                          sensors.height_patch(terrain, state.p, yaw), sensors.raycast(terrain, state.p, yaw))
        ctbr = to_ctbr(self.model.act(x, deterministic=True)[0])
        self.prev = (state.v, ctbr[..., 0])
        return ctbr
