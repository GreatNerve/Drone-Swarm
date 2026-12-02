import numpy as np

from swarmv2.config import VehicleConfig
from swarmv2.safety.vo_shield import ShieldConfig, VelocityObstacleShield, project_velocity
from swarmv2.sim.physics import SwarmState


def test_halfspace_projection_removes_velocity_violation():
    desired = np.array([[1.0, -1.0, 0.0]])
    normal = np.array([[0.0, 1.0, 0.0]])
    projected = project_velocity(desired, normal, minimum_speed=0.0)
    assert projected[0, 1] == 0.0
    assert projected[0, 0] == 1.0


def test_shield_is_explicit_and_counts_interventions():
    state = SwarmState.hover(1, 2, altitude=3.0)
    action = np.zeros((1, 2, 4))
    action[..., 0] = 0.41
    shield = VelocityObstacleShield(ShieldConfig(enabled=False))
    normal = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    unchanged, changed = shield.apply(action, state, clearance=np.array([[0.2, 2.0]]),
                                      clearance_normal=normal)
    assert np.array_equal(unchanged, action) and not changed.any() and shield.interventions == 0
    shield = VelocityObstacleShield(ShieldConfig(enabled=True))
    projected, changed = shield.apply(action, state, clearance=np.array([[0.2, 2.0]]),
                                      clearance_normal=normal)
    assert changed[0, 0] and not changed[0, 1]
    assert shield.interventions == 1 and not np.array_equal(projected[0, 0], action[0, 0])


def test_shield_does_not_override_a_vehicle_moving_away_from_a_surface():
    state = SwarmState.hover(1, 1, altitude=3.0)
    state.velocity[0, 0] = (-2.0, 0.0, 0.0)
    action = np.zeros((1, 1, 4))
    action[..., 0] = 0.41
    shield = VelocityObstacleShield()
    projected, changed = shield.apply(action, state, clearance=np.array([[1.0]]),
                                      clearance_normal=np.array([[[-1.0, 0.0, 0.0]]]))
    assert not changed.any() and np.array_equal(projected, action)


def test_shield_attitude_command_is_bounded_and_does_not_accumulate_spin():
    state = SwarmState.hover(1, 1, altitude=1.0)
    state.velocity[0, 0] = (2.0, 0.0, 0.0)
    action = np.zeros((1, 1, 4))
    action[..., 0] = 0.41
    shield = VelocityObstacleShield()
    first, changed = shield.apply(action, state, clearance=np.array([[0.5]]),
                                  clearance_normal=np.array([[[-1.0, 0.0, 0.0]]]))
    second, _ = shield.apply(action, state, clearance=np.array([[0.5]]),
                             clearance_normal=np.array([[[-1.0, 0.0, 0.0]]]))
    assert changed[0, 0]
    assert np.isfinite(first).all() and np.all(np.abs(first[..., 1:]) <= 6.0)
    assert np.allclose(first, second)


def test_differentiable_projection_preserves_autograd_when_torch_is_available():
    import pytest
    torch = pytest.importorskip("torch")
    from swarmv2.safety.differentiable_qp import project_halfspaces

    desired = torch.tensor([[1.0, -1.0, 0.0, 0.5]], requires_grad=True)
    normals = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    bounds = torch.tensor([[0.0]])
    output = project_halfspaces(desired, normals, bounds)
    output.square().sum().backward()
    assert output[0, 1] == 0.0 and desired.grad is not None and torch.isfinite(desired.grad).all()
