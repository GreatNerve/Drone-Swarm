"""Deployment safety shield for CTBR policies (Layer 2).

Default "backup": roll each drone's CTBR command forward with the Layer 1 model; if the predicted clearance
to terrain or a neighbour breaches the margin, hand that drone to the geometric backup for `hold_s`
(pattern of v1's shield.py). Extension "hocbf": a high-order CBF QP on commanded acceleration, solved by
batched Dykstra projection, converted to CTBR by accel_to_ctbr. Moving obstacles are held static in the
prediction. Results with the shield on are reported separately via stats().
"""
import math
from dataclasses import dataclass

import torch

from swarmv2.config import GRAVITY_MPS2, SimConfig, VehicleConfig
from swarmv2.sim.aerodynamics import make_hooks
from swarmv2.sim.physics import physics_step, quat_to_matrix

_G = GRAVITY_MPS2


@dataclass(frozen=True)
class ShieldConfig:
    mode: str = "backup"           # "backup" | "hocbf"
    margin_m: float = 0.4          # hard surface margin (beyond the drone radius) to terrain/obstacles
    nb_margin_m: float = 0.25      # surface gap margin between drones
    horizon_s: float = 0.8
    rollout_dt: float = 0.04
    command_hold_s: float = 0.2    # command held this long, then rates zero at hover thrust (coast)
    hold_s: float = 0.5
    control_dt: float = 0.02
    k_brake: float = 2.5
    k_repel: float = 6.0
    alpha1: float = 3.0            # HOCBF class-K gains
    alpha2: float = 3.0
    max_accel: float = 12.0
    neighbours: int = 3


def accel_to_ctbr(state, accel, vehicle=VehicleConfig(), k_att=7.0, max_rate=8.0, yaw_gain=2.0):
    """Geometric tracking layer: desired world acceleration (W, D, 3) to CTBR (W, D, 4)."""
    rot = quat_to_matrix(state.q)
    zb = rot[..., :, 2]
    gravity = torch.tensor((0.0, 0.0, _G), dtype=accel.dtype, device=accel.device)
    force = vehicle.mass_kg * (accel + gravity)
    zdes = force / force.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    thrust = (force * zb).sum(-1).clamp(0.05 * vehicle.mass_kg * _G, 0.95 * 4 * vehicle.max_motor_thrust_n)
    err = (rot.transpose(-1, -2) @ torch.cross(zb, zdes, dim=-1).unsqueeze(-1)).squeeze(-1)
    w, x, y, z = state.q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    rates = torch.stack((k_att * err[..., 0], k_att * err[..., 1], -yaw_gain * yaw), -1).clamp(-max_rate, max_rate)
    return torch.cat((thrust.unsqueeze(-1), rates), -1)


class VOShield:
    def __init__(self, vehicle=VehicleConfig(), sim=SimConfig(), cfg=ShieldConfig(), backup=None, enabled=True):
        """backup: optional callable (state, ctx) -> CTBR (W, D, 4), e.g. the geometric baseline; ctx holds
        clear (W, D), direction (W, D, 3) toward the nearest surface, delta/dist (W, D, D) pair geometry."""
        self.vehicle, self.sim, self.cfg, self.enabled = vehicle, sim, cfg, enabled
        self.backup = backup or self._geometric_backup
        self.hold_steps = max(1, round(cfg.hold_s / cfg.control_dt))
        self.reset()

    def reset(self):
        self.remaining = None
        self.decisions = self.interventions = self.triggers = 0

    def set_enabled(self, on):
        self.enabled = bool(on)

    def stats(self):
        return {"enabled": self.enabled, "mode": self.cfg.mode, "decisions": self.decisions,
                "interventions": self.interventions, "triggers": self.triggers,
                "intervention_rate": self.interventions / max(1, self.decisions)}

    def __call__(self, state, action, terrain, wind=None, others=None):
        """others: optional receiver-side (p, v) of every drone, each (W, D, D, 3) (sim.comms); neighbours are
        then predicted at constant velocity from them (decentralised). None uses the true states and actions."""
        if not self.enabled:
            return action
        self.others = others
        with torch.no_grad():
            if self.cfg.mode == "hocbf":
                return self._hocbf(state, action, terrain)
            return self._backup(state, action, terrain, wind)

    def _neighbours(self, state):
        """Positions and velocities of drone j as seen by drone i (W, D, D, 3)."""
        if getattr(self, "others", None) is not None:
            return self.others
        n = state.p.shape[1]
        return state.p.unsqueeze(1).expand(-1, n, -1, -1), state.v.unsqueeze(1).expand(-1, n, -1, -1)

    # ---------- predictive backup switch ----------

    def _rollout(self, state, action, wind):
        c = self.cfg
        n_hold = max(1, round(c.command_hold_s / c.rollout_dt))
        n_steps = max(n_hold, round(c.horizon_s / c.rollout_dt))
        drag = make_hooks(self.vehicle, wind=wind, downwash=False)["drag_body"]
        hover = self.vehicle.mass_kg * _G
        s, points = state, []
        for k in range(n_steps):
            if k < n_hold:
                a = action
            else:
                r33 = quat_to_matrix(s.q)[..., 2, 2].clamp_min(0.5)
                a = torch.cat(((hover / r33).unsqueeze(-1), torch.zeros_like(action[..., 1:])), -1)
            s = physics_step(s, a, c.rollout_dt, self.vehicle, self.sim, drag, None)
            points.append(s.p)
        return torch.stack(points, 2)  # (W, D, T, 3)

    @staticmethod
    def _self_masked(dist, extra_dims=0):
        eye = torch.eye(dist.shape[1], dtype=torch.bool, device=dist.device)
        eye = eye.reshape(1, *eye.shape, *([1] * extra_dims))
        return dist.masked_fill(eye, math.inf)

    def _context(self, state, terrain):
        clear, direction = terrain.clearance(state.p)
        delta = state.p.unsqueeze(2) - self._neighbours(state)[0]  # i minus j
        return {"clear": clear, "direction": direction, "delta": delta,
                "dist": self._self_masked(delta.norm(dim=-1))}

    def _backup(self, state, action, terrain, wind):
        c, r = self.cfg, self.vehicle.collision_radius_m
        pts = self._rollout(state, action, wind)
        pred_t = terrain.clearance(pts)[0].min(-1).values - r
        if getattr(self, "others", None) is None:
            pair = (pts.unsqueeze(2) - pts.unsqueeze(1)).norm(dim=-1)  # (W, D, D, T)
        else:
            op, ov = self.others
            t = c.rollout_dt * torch.arange(1, pts.shape[2] + 1, device=pts.device, dtype=pts.dtype)
            nb = op.unsqueeze(3) + ov.unsqueeze(3) * t.view(1, 1, 1, -1, 1)
            pair = (pts.unsqueeze(2) - nb).norm(dim=-1)
        pred_n = self._self_masked(pair, 1).amin(dim=(2, 3)) - 2 * r
        ctx = self._context(state, terrain)
        cur_t, cur_n = ctx["clear"] - r, ctx["dist"].amin(-1) - 2 * r
        breach = (((pred_t < c.margin_m) & (pred_t < cur_t)) | (pred_t < 0.0)
                  | ((pred_n < c.nb_margin_m) & (pred_n < cur_n)) | (pred_n < 0.0))
        if self.remaining is None or self.remaining.shape != breach.shape:
            self.remaining = torch.zeros(breach.shape, dtype=torch.long, device=breach.device)
        fresh = breach & (self.remaining == 0)
        self.remaining = torch.where(fresh, torch.full_like(self.remaining, self.hold_steps), self.remaining)
        active = self.remaining > 0
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.decisions += breach.numel()
        self.interventions += int(active.sum())
        self.triggers += int(fresh.sum())
        if not bool(active.any()):
            return action
        return torch.where(active.unsqueeze(-1), self.backup(state, ctx), action)

    def _geometric_backup(self, state, ctx):
        """Brake and push away from the nearest surface and neighbours, tracked by the geometric layer."""
        c, r = self.cfg, self.vehicle.collision_radius_m
        weight = ((c.margin_m * 2 - (ctx["clear"] - r)) / (c.margin_m * 2)).clamp(0, 1.5).unsqueeze(-1)
        accel = -c.k_brake * state.v - c.k_repel * weight * ctx["direction"]
        w_n = ((c.nb_margin_m * 2 - (ctx["dist"] - 2 * r)) / (c.nb_margin_m * 2)).clamp(0, 1.5)
        unit = ctx["delta"] / ctx["dist"].clamp_min(1e-6).unsqueeze(-1)
        accel = accel + c.k_repel * (w_n.unsqueeze(-1) * unit).sum(2)
        return accel_to_ctbr(state, accel.clamp(-c.max_accel, c.max_accel), self.vehicle)

    # ---------- HOCBF extension ----------

    def _hocbf(self, state, action, terrain):
        """n.a <= -(a1+a2) n.(v_i - v_j) + a1 a2 h per surface/neighbour (n points toward the obstacle)."""
        c, r = self.cfg, self.vehicle.collision_radius_m
        gravity = torch.tensor((0.0, 0.0, _G), dtype=action.dtype, device=action.device)
        a_nom = quat_to_matrix(state.q)[..., :, 2] * (action[..., :1] / self.vehicle.mass_kg) - gravity
        ctx = self._context(state, terrain)
        gain, gain_sum = c.alpha1 * c.alpha2, c.alpha1 + c.alpha2
        n_t = ctx["direction"]
        h_t = ctx["clear"] - r - c.margin_m * 0.5
        normals, bounds = [n_t], [-gain_sum * (n_t * state.v).sum(-1) + gain * h_t]
        k = min(c.neighbours, state.p.shape[1] - 1)
        if k > 0:
            dist, idx = ctx["dist"].topk(k, dim=-1, largest=False)
            op, ov = self._neighbours(state)
            for j in range(k):
                other = idx[..., j, None, None].expand(-1, -1, 1, 3)
                n = (op.gather(2, other)[:, :, 0] - state.p) / dist[..., j].clamp_min(1e-6).unsqueeze(-1)
                rel_v = state.v - ov.gather(2, other)[:, :, 0]
                normals.append(n)
                bounds.append(-gain_sum * (n * rel_v).sum(-1) + gain * (dist[..., j] - 2 * r - c.nb_margin_m))
        x, duals = a_nom.clone(), [torch.zeros_like(a_nom) for _ in normals]
        for _ in range(8):  # Dykstra: exact projection onto the intersection of half-spaces
            for i, (n, b) in enumerate(zip(normals, bounds)):
                y = x + duals[i]
                x_new = y - ((n * y).sum(-1) - b).clamp_min(0).unsqueeze(-1) * n
                duals[i] = y - x_new
                x = x_new
        x = x.clamp(-c.max_accel, c.max_accel)
        active = (x - a_nom).norm(dim=-1) > 1e-3
        self.decisions += active.numel()
        self.interventions += int(active.sum())
        self.triggers += int(active.sum())
        if not bool(active.any()):
            return action
        return torch.where(active.unsqueeze(-1), accel_to_ctbr(state, x, self.vehicle), action)
