"""Batched quad-X rigid-body simulator in PyTorch over tensors shaped (n_worlds, n_drones, ...).

Frames: world z up, gravity -z; body x forward, y left, z up. Quaternions are Hamilton, w first, and
rotate body vectors into the world (R_WB). Every operation is a torch op, so device and dtype follow the
input tensors and gradients flow from outputs back to actions (clamps pass zero gradient when active).

Action (CTBR): u = [c_cmd (total thrust, N), wx_cmd, wy_cmd, wz_cmd (body rates, rad/s)].
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

from swarmv2.config import GRAVITY_MPS2, SimConfig, VehicleConfig

# Motor order: front-right, rear-left, front-left, rear-right (PX4 quad-X). The sign is the direction of
# each rotor's yaw reaction torque about body +z: front-right and rear-left spin CCW seen from above.
MOTOR_XY = ((1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0))
MOTOR_YAW_SIGN = (-1.0, -1.0, 1.0, 1.0)


@dataclass
class QuadState:
    p: torch.Tensor       # (W, D, 3) world position, m
    v: torch.Tensor       # (W, D, 3) world velocity, m/s
    q: torch.Tensor       # (W, D, 4) unit quaternion body to world, w first
    omega: torch.Tensor   # (W, D, 3) body rates, rad/s
    thrust: torch.Tensor  # (W, D, 4) lagged motor thrusts, N


def hover_state(n_worlds, n_drones, vehicle=VehicleConfig(), device="cpu", dtype=torch.float32, p=None):
    """Level drones at rest with every motor at hover thrust m g / 4."""
    shape = (n_worlds, n_drones)
    zeros = torch.zeros(*shape, 3, device=device, dtype=dtype)
    q = torch.zeros(*shape, 4, device=device, dtype=dtype)
    q[..., 0] = 1.0
    thrust = torch.full((*shape, 4), vehicle.mass_kg * GRAVITY_MPS2 / 4, device=device, dtype=dtype)
    position = zeros.clone() if p is None else torch.as_tensor(p, device=device, dtype=dtype).expand(*shape, 3).clone()
    return QuadState(position, zeros.clone(), q, zeros.clone(), thrust)


# ---------- quaternions ----------

def quat_multiply(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw), dim=-1)


def quat_normalize(q):
    return q / q.norm(dim=-1, keepdim=True)


def quat_to_matrix(q):
    """Rotation matrix R_WB (..., 3, 3) of a unit quaternion."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
                       dim=-1).reshape(*q.shape[:-1], 3, 3)


def quat_integrate(q, omega, dt):
    """One Euler step of q_dot = 0.5 q (x) [0, omega], then renormalisation."""
    omega_quat = torch.cat((torch.zeros_like(omega[..., :1]), omega), dim=-1)
    return quat_normalize(q + 0.5 * dt * quat_multiply(q, omega_quat))


# ---------- mixer, rate loop, motors ----------

@lru_cache(maxsize=None)
def _constants(vehicle, sim, device, dtype):
    d = vehicle.arm_m / 2 ** 0.5
    x = torch.tensor([xy[0] for xy in MOTOR_XY], dtype=torch.float64) * d
    y = torch.tensor([xy[1] for xy in MOTOR_XY], dtype=torch.float64) * d
    yaw = torch.tensor(MOTOR_YAW_SIGN, dtype=torch.float64) * vehicle.yaw_torque_ratio_m
    mixer = torch.stack((torch.ones(4, dtype=torch.float64), y, -x, yaw))  # [c, tau_x, tau_y, tau_z] = M f
    as_t = lambda value: torch.as_tensor(value, dtype=dtype, device=device)
    return {"mixer": as_t(mixer), "mixer_inv": as_t(torch.linalg.inv(mixer)),
            "J": as_t(vehicle.inertia_kg_m2), "D": as_t(vehicle.angular_damping),
            "kp": as_t(sim.rate_gain), "g": as_t((0.0, 0.0, -GRAVITY_MPS2))}


def constants(vehicle, sim, like):
    return _constants(vehicle, sim, like.device, like.dtype)


def mix(thrusts, vehicle=VehicleConfig()):
    """Motor thrusts (..., 4) to the wrench [collective thrust, tau_x, tau_y, tau_z] (..., 4)."""
    return thrusts @ constants(vehicle, SimConfig(), thrusts)["mixer"].T


def unmix(wrench, vehicle=VehicleConfig()):
    """Inverse mixer: wrench (..., 4) to unclipped motor thrusts (..., 4)."""
    return wrench @ constants(vehicle, SimConfig(), wrench)["mixer_inv"].T


def motor_commands(state, action, vehicle=VehicleConfig(), sim=SimConfig()):
    """CTBR to clipped motor thrust commands: P rate loop (scaled by J) plus gyroscopic feed-forward."""
    k = constants(vehicle, sim, action)
    j_omega = k["J"] * state.omega
    torque = k["J"] * k["kp"] * (action[..., 1:] - state.omega) + torch.cross(state.omega, j_omega, dim=-1)
    wrench = torch.cat((action[..., :1], torque), dim=-1)
    return torch.clamp(unmix(wrench, vehicle), 0.0, vehicle.max_motor_thrust_n)


def motor_lag(thrust, command, tau, dt):
    """Exact discretisation of the first-order lag thrust_dot = (command - thrust) / tau."""
    return thrust + (1.0 - math.exp(-dt / tau)) * (command - thrust)


# ---------- dynamics ----------

def _force(hook, state):
    if hook is None:
        return torch.zeros_like(state.v)
    return hook(state) if callable(hook) else hook


def physics_step(state, action, dt, vehicle=VehicleConfig(), sim=SimConfig(), drag_body=None, external_world=None):
    """One semi-implicit Euler step.

    drag_body: body-frame force (W, D, 3) or a callable state -> force (aerodynamics, P1b).
    external_world: world-frame force, e.g. downwash, never rotated by R_WB; tensor or callable.
    """
    k = constants(vehicle, sim, action)
    thrust = motor_lag(state.thrust, motor_commands(state, action, vehicle, sim), vehicle.motor_lag_s, dt)
    wrench = mix(thrust, vehicle)
    body_force = F.pad(wrench[..., :1], (2, 0)) + _force(drag_body, state)
    rotation = quat_to_matrix(state.q)
    accel = (rotation @ body_force.unsqueeze(-1)).squeeze(-1) / vehicle.mass_kg
    accel = accel + _force(external_world, state) / vehicle.mass_kg + k["g"]
    j_omega = k["J"] * state.omega
    omega_dot = (wrench[..., 1:] - torch.cross(state.omega, j_omega, dim=-1) - k["D"] * state.omega) / k["J"]
    omega = state.omega + dt * omega_dot
    v = state.v + dt * accel
    return QuadState(state.p + dt * v, v, quat_integrate(state.q, omega, dt), omega, thrust)


def step(state, action, vehicle=VehicleConfig(), sim=SimConfig(), substeps=None, drag_body=None, external_world=None):
    """One control step: `substeps` physics steps at sim.physics_hz with the action held (zero-order hold)."""
    substeps = sim.substeps if substeps is None else substeps
    dt = 1.0 / sim.physics_hz
    for _ in range(substeps):
        state = physics_step(state, action, dt, vehicle, sim, drag_body, external_world)
    return state

