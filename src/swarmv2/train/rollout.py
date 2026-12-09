"""Differentiable single-drone flight over flat ground (z = 0) with per-world physics parameters and OU gusts.

Reuses sim.physics building blocks; mass, drag scale and motor lag are per-world tensors here, which
physics.step (scalar VehicleConfig) does not support. Smooth penalties only, no contact.
"""
import math

import torch
import torch.nn.functional as F

from swarmv2.config import AeroConfig, SimConfig, VehicleConfig
from swarmv2.policy import observations as ob
from swarmv2.policy.reward import RewardConfig, reward
from swarmv2.policy.wind_estimator import WindHistory, step_features
from swarmv2.sim import physics
from swarmv2.sim.aerodynamics import drag_force_body, ou_update
from swarmv2.sim.physics import QuadState, quat_to_matrix

SLOW_RADIUS_M = 2.0
CRUISE_DISTANCE_M = 100.0


def physics_substep(state, action, dt, params, wind, vehicle, sim):
    k = physics.constants(vehicle, sim, action)
    cmd = physics.motor_commands(state, action, vehicle, sim)
    thrust = state.thrust + (1.0 - torch.exp(-dt / params.tau_m)) * (cmd - state.thrust)
    wrench = physics.mix(thrust, vehicle)
    drag = params.drag_scale * drag_force_body(state, wind, vehicle.drag_linear, vehicle.drag_quadratic)
    body_force = F.pad(wrench[..., :1], (2, 0)) + drag
    accel = (quat_to_matrix(state.q) @ body_force.unsqueeze(-1)).squeeze(-1) / params.mass + k["g"]
    j_omega = k["J"] * state.omega
    omega = state.omega + dt * (wrench[..., 1:] - torch.cross(state.omega, j_omega, dim=-1) - k["D"] * state.omega) / k["J"]
    v = state.v + dt * accel
    return QuadState(state.p + dt * v, v, physics.quat_integrate(state.q, omega, dt), omega, thrust)


def _decay(x, gamma):
    return x * gamma + x.detach() * (1.0 - gamma)


def tilt_of(q):
    r = quat_to_matrix(q)
    return torch.atan2(torch.sqrt(r[..., 0, 2] ** 2 + r[..., 1, 2] ** 2 + 1e-9), r[..., 2, 2])


class FlightSim:
    """W worlds x 1 drone. Missions: hover at an offset target, or cruise toward a target CRUISE_DISTANCE_M away."""

    def __init__(self, params, vehicle=VehicleConfig(), sim=SimConfig(), aero=AeroConfig(), seed=0, window=20,
                 reward_cfg=RewardConfig()):
        self.params, self.vehicle, self.sim, self.aero, self.reward_cfg = params, vehicle, sim, aero, reward_cfg
        self.n = params.mass.shape[0]
        self.device, self.dtype = params.mass.device, params.mass.dtype
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        z = torch.zeros(self.n, 1, device=self.device, dtype=self.dtype)
        self.alpha, self.target_agl, self.formation_weight = z.clone(), z + 3.0, z.clone()
        self.state = physics.hover_state(self.n, 1, vehicle, self.device, self.dtype)
        self.target = torch.zeros(self.n, 1, 3, device=self.device, dtype=self.dtype)
        self.integral = torch.zeros_like(self.target)
        self.gust = torch.zeros_like(self.target)
        self.u_prev = torch.zeros(self.n, 1, 4, device=self.device, dtype=self.dtype)
        self.history = WindHistory((self.n, 1), window, self.device, self.dtype)
        self.t = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.reset(torch.ones(self.n, dtype=torch.bool, device=self.device))

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.generator, device=self.device, dtype=self.dtype)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.generator, device=self.device, dtype=self.dtype)

    def wind(self):
        return self.params.wind_mean + self.gust

    @torch.no_grad()
    def reset(self, mask, alpha=None, cruise=None, offset_m=2.0):
        """Reset worlds where mask (W,) is true. alpha / cruise: optional (W,) overrides."""
        n, m = self.n, mask.view(-1, 1)
        m3 = m.unsqueeze(-1)
        yaw = (2 * self._rand(n, 1) - 1) * math.pi
        q = torch.zeros(n, 1, 4, device=self.device, dtype=self.dtype)
        q[..., 0], q[..., 3] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        p0 = torch.zeros(n, 1, 3, device=self.device, dtype=self.dtype)
        p0[..., 2] = self.target_agl
        hover = (self.params.mass * physics.GRAVITY_MPS2 / 4).expand(n, 1, 4)
        fresh = QuadState(p0, 0.3 * self._randn(n, 1, 3), q, torch.zeros_like(p0), hover.clone())
        self.state = QuadState(*(torch.where(m3, a, b) for a, b in zip(
            (fresh.p, fresh.v, fresh.q, fresh.omega, fresh.thrust),
            (self.state.p, self.state.v, self.state.q, self.state.omega, self.state.thrust))))
        if alpha is None:
            r = self._rand(n, 1)
            alpha = torch.where(r < 0.3, torch.zeros_like(r), torch.where(r < 0.6, torch.ones_like(r), self._rand(n, 1)))
        else:
            alpha = alpha.view(-1, 1).to(self.dtype)
        cruise = (self._rand(n, 1) < 0.5) if cruise is None else cruise.view(-1, 1)
        heading = (2 * self._rand(n, 1) - 1) * math.pi
        far = torch.stack((torch.cos(heading), torch.sin(heading), torch.zeros_like(heading)), -1) * CRUISE_DISTANCE_M
        near = offset_m * (2 * self._rand(n, 1, 3) - 1) * p0.new_tensor((1.0, 1.0, 0.5))
        target = p0 + torch.where(cruise.unsqueeze(-1), far, near)
        self.alpha = torch.where(m, alpha, self.alpha)
        self.target = torch.where(m3, target, self.target)
        self.integral = torch.where(m3, torch.zeros_like(self.integral), self.integral)
        self.gust = torch.where(m3, self.aero.sigma_g_mps * self._randn(n, 1, 3), self.gust)
        self.u_prev = torch.where(m3, self.u_prev.new_tensor((1 / 3, 0.5, 0.5, 0.5)).expand_as(self.u_prev), self.u_prev)
        self.history.reset(m)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)

    def observe(self, estimator):
        s = self.state
        wind_est = estimator(self.history.buffer)
        cond = ob.conditioning(self.alpha, self.target_agl, self.formation_weight)
        obs = ob.ego_features(s.q, s.v, s.omega, self.target - s.p, self.integral, wind_est.detach(), cond)
        return obs, wind_est

    def v_target(self, err):
        dist = err.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cap = ob.cruise_speed_cap(self.alpha).unsqueeze(-1)
        return cap * err / dist * torch.clamp(dist / SLOW_RADIUS_M, max=1.0)

    def step(self, ctbr, x, grad_decay=None):
        """Advance one control step; returns reward (W, 1), terms, info. x: normalised action in [0, 1]."""
        dt = 1.0 / self.sim.physics_hz
        prev, wind = self.state, self.wind()
        state = prev
        for _ in range(self.sim.substeps):
            state = physics_substep(state, ctbr, dt, self.params, wind, self.vehicle, self.sim)
        if grad_decay is not None:
            state = QuadState(*(_decay(t, grad_decay) for t in (state.p, state.v, state.q, state.omega, state.thrust)))
        self.state = state
        dt_c = 1.0 / self.sim.control_hz
        accel = (state.v - prev.v) * self.sim.control_hz
        err = self.target - state.p
        self.integral = ob.update_integral(self.integral, err.detach(), self.alpha, dt_c)
        tilt = tilt_of(state.q)
        agl = state.p[..., 2]
        n_obs = torch.zeros_like(state.p)
        n_obs[..., 2] = -1.0
        r, terms = reward(self.alpha, err, state.v, self.v_target(err).detach(), err, self.formation_weight,
                          state.omega, accel, tilt, agl - self.target_agl, agl, n_obs, x, self.u_prev, self.reward_cfg)
        self.history.push(step_features(state.q, state.v, prev.v, ctbr[..., 0], self.vehicle, self.sim))
        self.u_prev = x.detach()
        with torch.no_grad():
            self.gust = ou_update(self.gust, dt_c, self.aero.sigma_g_mps, self.aero.tau_g_s, self._randn(self.n, 1, 3))
        self.t += 1
        crashed = ((agl < 0.05) | (tilt > math.radians(80)) | (err.norm(dim=-1) > CRUISE_DISTANCE_M + 20)
                   | ~torch.isfinite(state.p).all(-1)).squeeze(-1).detach()
        return r, terms, {"crashed": crashed, "tilt": tilt.detach(), "wind": wind}

    def detach(self):
        s = self.state
        self.state = QuadState(s.p.detach(), s.v.detach(), s.q.detach(), s.omega.detach(), s.thrust.detach())

    _FIELDS = ("alpha", "target_agl", "formation_weight", "target", "integral", "gust", "u_prev", "t")

    def state_dict(self):
        d = {k: getattr(self, k).detach().clone() for k in self._FIELDS}
        d.update(state={k: v.detach().clone() for k, v in vars(self.state).items()}, params=vars(self.params).copy(),
                 history=self.history.buffer.clone(), generator=self.generator.get_state())
        return d

    def load_state_dict(self, d):
        for k in self._FIELDS:
            setattr(self, k, d[k].to(self.device))
        self.state = QuadState(**{k: v.to(self.device) for k, v in d["state"].items()})
        self.params = type(self.params)(**{k: v.to(self.device) for k, v in d["params"].items()})
        self.history.buffer = d["history"].to(self.device)
        self.generator.set_state(d["generator"].cpu())
