import math

import pytest
import torch

from swarmv2.config import GRAVITY_MPS2, SimConfig, VehicleConfig
from swarmv2.sim import physics

VEHICLE = VehicleConfig()
SIM = SimConfig()
HOVER_C = VEHICLE.mass_kg * GRAVITY_MPS2


def ctbr(n_worlds, n_drones, c=HOVER_C, rates=(0.0, 0.0, 0.0), dtype=torch.float32):
    return torch.tensor((c, *rates), dtype=dtype).expand(n_worlds, n_drones, 4).clone()


def test_quaternion_stays_unit_after_10k_steps_of_random_rates():
    generator = torch.Generator().manual_seed(0)
    state = physics.hover_state(16, 4)
    dt = 1.0 / SIM.physics_hz
    for _ in range(10_000):
        omega = (torch.rand(16, 4, 3, generator=generator) - 0.5) * 12.0
        state.q = physics.quat_integrate(state.q, omega, dt)
    assert torch.allclose(state.q.norm(dim=-1), torch.ones(16, 4), atol=1e-5)


def test_free_fall_with_zero_thrust_matches_half_g_t_squared():
    state = physics.hover_state(2, 3, dtype=torch.float64)
    state.thrust.zero_()
    action = ctbr(2, 3, c=0.0, dtype=torch.float64)
    control_steps = 50  # 1 s at 50 Hz
    for _ in range(control_steps):
        state = physics.step(state, action)
    expected = -0.5 * GRAVITY_MPS2 * 1.0 ** 2
    assert torch.allclose(state.p[..., 2], torch.full((2, 3), expected, dtype=torch.float64), rtol=0.01)
    assert torch.allclose(state.p[..., :2], torch.zeros(2, 3, 2, dtype=torch.float64))


def test_hover_thrust_keeps_the_drone_still():
    state = physics.hover_state(2, 2, p=(1.0, -2.0, 3.0))
    assert torch.allclose(state.thrust, torch.full((2, 2, 4), HOVER_C / 4))
    action = ctbr(2, 2)
    for _ in range(100):  # 2 s
        state = physics.step(state, action)
    assert torch.allclose(state.p, torch.tensor((1.0, -2.0, 3.0)).expand(2, 2, 3), atol=1e-3)
    assert state.v.abs().max() < 1e-3 and state.omega.abs().max() < 1e-4


def test_mixer_round_trips_and_clips_motor_commands():
    thrusts = torch.rand(5, 3, 4, dtype=torch.float64) * VEHICLE.max_motor_thrust_n
    assert torch.allclose(physics.unmix(physics.mix(thrusts)), thrusts)
    wrench = torch.randn(5, 3, 4, dtype=torch.float64)
    assert torch.allclose(physics.mix(physics.unmix(wrench)), wrench)
    state = physics.hover_state(1, 1)
    command = physics.motor_commands(state, ctbr(1, 1, c=100.0, rates=(50.0, 0.0, 0.0)))
    assert command.min() >= 0.0 and command.max() <= VEHICLE.max_motor_thrust_n


def test_yaw_rate_command_produces_positive_yaw_rate():
    state = physics.hover_state(1, 1)
    for _ in range(50):
        state = physics.step(state, ctbr(1, 1, rates=(0.0, 0.0, 1.0)))
    w, x, y, z = state.q[0, 0].tolist()
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    assert state.omega[0, 0, 2] == pytest.approx(1.0, abs=0.05)
    assert yaw > 0.5 and state.omega[0, 0, :2].abs().max() < 1e-4


def test_roll_rate_command_tilts_toward_negative_y_and_moves_that_way():
    state = physics.hover_state(1, 1)
    for _ in range(10):
        state = physics.step(state, ctbr(1, 1, rates=(1.0, 0.0, 0.0)))
    assert state.omega[0, 0, 0] > 0.5
    assert physics.quat_to_matrix(state.q)[0, 0, 1, 2] < 0  # body z leans toward world -y
    for _ in range(10):
        state = physics.step(state, ctbr(1, 1))
    assert state.v[0, 0, 1] < 0


def test_batch_shape_4_by_8():
    state = physics.hover_state(4, 8)
    action = ctbr(4, 8) + torch.randn(4, 8, 4) * 0.5
    state = physics.step(state, action)
    assert state.p.shape == state.v.shape == state.omega.shape == (4, 8, 3)
    assert state.q.shape == state.thrust.shape == (4, 8, 4)


def test_external_world_force_is_not_rotated_and_drag_hook_is_body_frame():
    state = physics.hover_state(1, 2)
    state.q[0, 1] = torch.tensor((math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)))  # yaw 90 deg
    push = torch.tensor((1.0, 0.0, 0.0)).expand(1, 2, 3)
    pushed = physics.physics_step(state, ctbr(1, 2), 0.01, external_world=push)
    assert torch.allclose(pushed.v[0, 0], pushed.v[0, 1], atol=1e-6) and pushed.v[0, 0, 0] > 0
    dragged = physics.physics_step(state, ctbr(1, 2), 0.01, drag_body=lambda s: push)
    assert dragged.v[0, 0, 0] > 0 and dragged.v[0, 1, 1] > 0  # body x of the yawed drone is world y


def test_no_nans_over_1000_random_steps_at_1024_by_8():
    generator = torch.Generator().manual_seed(1)
    state = physics.hover_state(1024, 8)
    scale = torch.tensor((4 * VEHICLE.max_motor_thrust_n, 12.0, 12.0, 6.0))
    for _ in range(1000):
        action = torch.rand(1024, 8, 4, generator=generator) * scale - torch.tensor((0.0, 6.0, 6.0, 3.0))
        state = physics.physics_step(state, action, 1.0 / SIM.physics_hz)
    for tensor in (state.p, state.v, state.q, state.omega, state.thrust):
        assert torch.isfinite(tensor).all()


def test_gradients_flow_from_final_position_to_actions():
    state = physics.hover_state(2, 3)
    actions = (ctbr(2, 3).unsqueeze(0).repeat(10, 1, 1, 1) + 0.1).requires_grad_(True)
    for t in range(10):
        state = physics.step(state, actions[t])
    state.p.sum().backward()
    assert torch.isfinite(actions.grad).all()
    assert actions.grad[0, ..., 0].abs().min() > 0  # early collective thrust moves the final position
