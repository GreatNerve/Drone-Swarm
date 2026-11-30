"""Batched drag, wind (mean + OU gusts + near-ground turbulence) and analytical downwash over (n_worlds, n_drones)."""
import math

import torch

from swarmv2.config import AeroConfig, VehicleConfig
from swarmv2.sim.physics import quat_to_matrix


def _per_axis(value, like):
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def drag_force_body(state, wind_world, Kd1, Kd2):
    """Body-frame drag (W, D, 3): v_rel = R_BW (v - wind); f = -Kd1 v_rel - Kd2 |v_rel| v_rel."""
    rotation = quat_to_matrix(state.q)
    v_rel = (rotation.transpose(-1, -2) @ (state.v - wind_world).unsqueeze(-1)).squeeze(-1)
    speed = (v_rel * v_rel).sum(-1, keepdim=True).sqrt()
    return -_per_axis(Kd1, v_rel) * v_rel - _per_axis(Kd2, v_rel) * speed * v_rel


def ou_update(x, dt, sigma, tau, noise):
    """Exact OU step: x' = a x + sigma sqrt(1 - a^2) n with a = exp(-dt / tau)."""
    a = math.exp(-dt / tau)
    return a * x + sigma * math.sqrt(1.0 - a * a) * noise


class WindField:
    """v_wind(p, t) = mean + gust + turbulence * max(0, 1 - agl / h_turb).

    The gust is one OU process per world shared by its drones; turbulence is one per drone.
    terrain_height: callable p (W, D, 3) -> ground height (W, D); without it there is no turbulence term.
    """

    def __init__(self, n_worlds, n_drones, mean=(0.0, 0.0, 0.0), aero=AeroConfig(), terrain_height=None,
                 device="cpu", dtype=torch.float32, seed=0):
        self.shape = (n_worlds, n_drones)
        self.aero, self.terrain_height = aero, terrain_height
        self.device, self.dtype = device, dtype
        self.mean = torch.as_tensor(mean, device=device, dtype=dtype)
        self.generator = torch.Generator(device=device)
        self.reset(seed)

    def _noise(self, *shape):
        return torch.randn(*shape, 3, generator=self.generator, device=self.device, dtype=self.dtype)

    def reset(self, seed):
        self.generator.manual_seed(int(seed))
        n_worlds, n_drones = self.shape
        self.gust = self.aero.sigma_g_mps * self._noise(n_worlds, 1)
        self.turb = self.aero.sigma_turb_mps * self._noise(n_worlds, n_drones)

    def step(self, dt):
        n_worlds, n_drones = self.shape
        self.gust = ou_update(self.gust, dt, self.aero.sigma_g_mps, self.aero.tau_g_s, self._noise(n_worlds, 1))
        self.turb = ou_update(self.turb, dt, self.aero.sigma_turb_mps, self.aero.tau_turb_s,
                              self._noise(n_worlds, n_drones))

    def sample(self, p):
        """World-frame wind (W, D, 3) at positions p (W, D, 3)."""
        mean = self.mean if self.mean.dim() < 2 else self.mean.unsqueeze(1)
        wind = mean + self.gust
        if self.terrain_height is not None:
            agl = p[..., 2] - self.terrain_height(p)
            weight = torch.clamp(1.0 - agl / self.aero.h_turb_m, 0.0, 1.0)
            wind = wind + weight.unsqueeze(-1) * self.turb
        return wind.expand(*p.shape[:-1], 3)


def downwash_force_world(p, k_dw, r_dw, h_dw, sigma_r, mask=None):
    """World-frame downwash (W, D, 3), force only in z on drone i from every drone j above it.

    Pair (i, j) acts when horizontal distance < r_dw and 0 < z_j - z_i < h_dw (strict, so self never acts);
    mask (W, D) bool disables both the source and the receiver of inactive drones.
    """
    delta = p.unsqueeze(1) - p.unsqueeze(2)  # [w, i, j] = p_j - p_i
    dr2 = (delta[..., :2] ** 2).sum(-1)
    dz = delta[..., 2]
    active = (dr2 < r_dw ** 2) & (dz > 0) & (dz < h_dw)
    if mask is not None:
        active = active & mask.unsqueeze(1) & mask.unsqueeze(2)
    magnitude = k_dw * torch.exp(-dr2 / (2 * sigma_r ** 2)) * (1.0 - dz / h_dw)
    fz = -torch.where(active, magnitude, torch.zeros_like(magnitude)).sum(-1)
    return torch.stack((torch.zeros_like(fz), torch.zeros_like(fz), fz), dim=-1)


def make_hooks(vehicle=VehicleConfig(), aero=AeroConfig(), wind=None, downwash=True, mask=None):
    """Keyword args for physics.step / physics_step: drag and downwash are recomputed from the state every substep.

    wind: WindField, a fixed world-frame wind tensor, or None (still air). Call wind.step(dt) once per control step.
    """
    def drag_body(state):
        if wind is None:
            wind_world = torch.zeros_like(state.v)
        elif hasattr(wind, "sample"):
            wind_world = wind.sample(state.p)
        else:
            wind_world = wind
        return drag_force_body(state, wind_world, vehicle.drag_linear, vehicle.drag_quadratic)

    def external_world(state):
        return downwash_force_world(state.p, aero.k_dw_n, aero.r_dw_m, aero.h_dw_m, aero.sigma_r_m, mask)

    return {"drag_body": drag_body, "external_world": external_world if downwash else None}
