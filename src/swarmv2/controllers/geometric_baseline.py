"""Classical baseline: batched geometric SE(3) position controller (Lee et al., CDC 2010; Mellinger & Kumar,
ICRA 2011) with PID on position, producing CTBR actions [c (N), wx, wy, wz (rad/s)] for physics.step.

The integral term cancels steady drag and wind offsets; it never sees the wind directly.
"""
import math
from dataclasses import dataclass

import torch

from swarmv2.config import GRAVITY_MPS2, SimConfig, VehicleConfig
from swarmv2.sim.physics import quat_to_matrix


@dataclass(frozen=True)
class BaselineGains:
    kp: tuple = (4.0, 4.0, 6.0)        # 1/s^2
    kv: tuple = (3.5, 3.5, 4.0)        # 1/s
    ki: tuple = (1.5, 1.5, 2.0)        # 1/s^3
    i_max_mps2: float = 6.0            # anti-windup: |ki * integral| per axis
    k_att: tuple = (7.0, 7.0, 3.0)     # attitude error to body-rate command, 1/s
    max_rate: tuple = (6.0, 6.0, 3.0)  # rad/s
    max_tilt_deg: float = 45.0
    max_yaw_step: float = 1.0          # rad, largest yaw error fed to the attitude loop


class GeometricController:
    def __init__(self, n_worlds, n_drones, vehicle=VehicleConfig(), sim=SimConfig(), gains=BaselineGains(),
                 device="cpu", dtype=torch.float32):
        self.vehicle, self.gains = vehicle, gains
        self.dt = 1.0 / sim.control_hz
        t = lambda value: torch.as_tensor(value, device=device, dtype=dtype)
        self.kp, self.kv, self.ki = t(gains.kp), t(gains.kv), t(gains.ki)
        self.k_att, self.max_rate = t(gains.k_att), t(gains.max_rate)
        self.i_limit = gains.i_max_mps2 / self.ki
        self.integral = torch.zeros(n_worlds, n_drones, 3, device=device, dtype=dtype)

    def reset(self, mask=None):
        """Zero the integral everywhere, or only where mask (W,) or (W,D) is true."""
        if mask is None:
            self.integral.zero_()
        else:
            mask = mask if mask.dim() == 2 else mask[:, None].expand(self.integral.shape[:2])
            self.integral[mask] = 0.0

    @staticmethod
    def agl_target(terrain, p_d, v_d, p, agl):
        """Target altitude = agl above the higher of the ground under the target and under the drone; the
        vertical feed-forward velocity follows the ground slope under the target."""
        h_t, gx, gy = terrain.height_and_grad(p_d[..., :2])
        h_p = terrain.height(p[..., :2])
        p_d, v_d = p_d.clone(), v_d.clone()
        p_d[..., 2] = torch.maximum(h_t, h_p) + agl
        v_d[..., 2] = gx * v_d[..., 0] + gy * v_d[..., 1]
        return p_d, v_d

    def __call__(self, state, p_d, v_d=None, yaw_d=None, a_d=None, terrain=None, agl=None):
        v_d = torch.zeros_like(p_d) if v_d is None else v_d
        if agl is not None:
            p_d, v_d = self.agl_target(terrain, p_d, v_d, state.p, agl)
        g = self.gains
        m = self.vehicle.mass_kg
        error = p_d - state.p
        self.integral = torch.maximum(torch.minimum(self.integral + error * self.dt, self.i_limit), -self.i_limit)
        acc = self.kp * error + self.kv * (v_d - state.v) + self.ki * self.integral
        if a_d is not None:
            acc = acc + a_d
        fz = (acc[..., 2] + GRAVITY_MPS2).clamp(min=0.2 * GRAVITY_MPS2)
        horizontal = acc[..., :2]
        limit = math.tan(math.radians(g.max_tilt_deg)) * fz
        scale = (limit / horizontal.norm(dim=-1).clamp(min=1e-9)).clamp(max=1.0)
        force = m * torch.cat((horizontal * scale[..., None], fz[..., None]), -1)

        rotation = quat_to_matrix(state.q)
        collective = (force * rotation[..., :, 2]).sum(-1).clamp(0.0, 4 * self.vehicle.max_motor_thrust_n)
        yaw_d = torch.zeros_like(p_d[..., 0]) if yaw_d is None else yaw_d
        # the vee-map attitude error vanishes near a 180 deg yaw error (tilt is then ignored): cap the yaw step
        w, x, y, z = state.q.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        yaw_d = yaw + torch.remainder(yaw_d - yaw + math.pi, 2 * math.pi).sub(math.pi).clamp(-g.max_yaw_step, g.max_yaw_step)
        b3 = force / force.norm(dim=-1, keepdim=True)
        b1c = torch.stack((torch.cos(yaw_d), torch.sin(yaw_d), torch.zeros_like(yaw_d)), -1)
        b2 = torch.cross(b3, b1c, dim=-1)
        b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        b1 = torch.cross(b2, b3, dim=-1)
        r_d = torch.stack((b1, b2, b3), -1)
        skew = r_d.transpose(-1, -2) @ rotation - rotation.transpose(-1, -2) @ r_d
        e_r = 0.5 * torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1)
        rates = torch.maximum(torch.minimum(-self.k_att * e_r, self.max_rate), -self.max_rate)
        return torch.cat((collective[..., None], rates), -1)


def shield_backup(vehicle=VehicleConfig(), sim=SimConfig(), gains=BaselineGains(), push_m=1.5):
    """VOShield backup (state, ctx) -> CTBR: this controller braking to a hold point pushed away from the nearest
    surface and from close neighbours, keeping the current heading. ctx comes from VOShield._context."""
    cache = {}

    def backup(state, ctx):
        shape = tuple(state.p.shape[:2])
        if cache.get("shape") != shape:
            cache.update(shape=shape, ctrl=GeometricController(*shape, vehicle, sim, gains, state.p.device,
                                                               state.p.dtype))
        ctrl = cache["ctrl"]
        ctrl.reset()
        r = vehicle.collision_radius_m
        away = -ctx["direction"] * (1.0 - (ctx["clear"] - r) / push_m).clamp(0, 1).unsqueeze(-1)
        unit = ctx["delta"] / ctx["dist"].clamp_min(1e-6).unsqueeze(-1)
        away = away + ((1.0 - (ctx["dist"] - 2 * r) / push_m).clamp(0, 1).unsqueeze(-1) * unit).sum(2)
        p_d = state.p + push_m * away
        w, x, y, z = state.q.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return ctrl(state, p_d, torch.zeros_like(p_d), yaw)

    return backup
