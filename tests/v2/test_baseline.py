"""Geometric SE(3) baseline: hover, disturbance rejection, integral removal of steady wind drag."""
import torch

from swarmv2.config import SimConfig, VehicleConfig
from swarmv2.controllers import BaselineGains, GeometricController
from swarmv2.sim import physics
from swarmv2.sim.aerodynamics import make_hooks

torch.set_flush_denormal(True)
SIM = SimConfig(physics_hz=200.0)  # 4 substeps keeps these tests fast; the rate loop is stable at 200 Hz


def fly(seconds, wind=None, ki=None, p0=(0.0, 0.0, 0.0), v0=(0.0, 0.0, 0.0)):
    """One drone per row of ki (default: the baseline gains); returns the final state and error norms (steps, W)."""
    n = 1 if ki is None else len(ki)
    state = physics.hover_state(n, 1, p=p0)
    state.v[:] = torch.tensor(v0)
    ctrl = GeometricController(n, 1, sim=SIM)
    if ki is not None:
        ctrl.ki = torch.tensor(ki)[:, None, :]
        ctrl.i_limit = BaselineGains().i_max_mps2 / ctrl.ki.clamp(min=1e-6)
    hooks = make_hooks(VehicleConfig(), wind=None if wind is None else torch.tensor(wind), downwash=False)
    target = torch.zeros(n, 1, 3)
    errors = []
    for _ in range(int(seconds * 50)):
        state = physics.step(state, ctrl(state, target), sim=SIM, **hooks)
        errors.append(state.p.norm(dim=-1)[:, 0].tolist())
    return state, torch.tensor(errors)


def test_hover_holds_without_wind():
    state, errors = fly(2.0)
    assert errors.max() < 0.02 and state.v.norm() < 0.02


def test_rejects_step_disturbance():
    state, errors = fly(6.0, p0=(1.0, -0.5, 0.5), v0=(2.0, 0.0, 0.0))
    assert errors.max() < 2.5 and errors[-1, 0] < 0.1 * errors.max()  # integral tail decays slowly
    assert torch.isfinite(state.q).all()


def test_integral_removes_steady_drag_offset():
    _, errors = fly(12.0, (5.0, 0.0, 0.0), ki=[BaselineGains().ki, (0.0, 0.0, 0.0)])
    assert errors[-1, 1] > 0.3 and errors[-1, 0] < 0.05
