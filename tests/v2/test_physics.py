import numpy as np
import pytest
import torch
from dataclasses import replace

from swarmv2.config import VehicleConfig
from swarmv2.controllers.geometric_baseline import GeometricBaseline
from swarmv2.geometry import minimum_pair_distance
from swarmv2.sim.aerodynamics import body_drag_force, downwash_force
from swarmv2.sim.bench import run as run_bench
from swarmv2.sim.physics import SwarmState, step
from swarmv2.sim.terrain import TERRAIN_KINDS, make_terrain
from swarmv2.sim.torch_physics import TorchSwarmState, torch_step
from swarmv2.viewer.scene import validate_frame


def _zero_state(worlds=1, drones=1, altitude=10.0):
    state = SwarmState.hover(worlds, drones, altitude=altitude)
    state.motor_thrust[...] = 0.0
    return state


def test_free_fall_matches_ballistic_solution():
    state = _zero_state()
    vehicle = replace(VehicleConfig(), drag_linear=(0.0, 0.0, 0.0), drag_quadratic=(0.0, 0.0, 0.0))
    action = np.zeros((1, 1, 4))
    for _ in range(50):
        state = step(state, action, vehicle=vehicle, dt=0.02, substeps=5, downwash=False)
    distance_fallen = 10.0 - state.position[0, 0, 2]
    assert distance_fallen == pytest.approx(0.5 * 9.81 * 1.0 ** 2, rel=1e-3)


def test_quaternion_norm_drift_over_5000_steps():
    state = TorchSwarmState.hover(1, 1, altitude=5.0)
    action = torch.tensor([[[0.409, 0.2, 0.2, 0.2]]])
    error = torch.zeros(())
    for _ in range(5000):
        state = torch_step(state, action, downwash=False)
        error = torch.maximum(error, (torch.linalg.vector_norm(state.quaternion, dim=-1) - 1).abs().max())
    assert error.item() < 1e-5


def test_body_drag_linear_and_quadratic_terms():
    vehicle = VehicleConfig()
    force = body_drag_force(np.array([[[10.0, 0.0, 0.0]]]), np.zeros((1, 1, 3)),
                            np.array([[[1.0, 0.0, 0.0, 0.0]]]), vehicle)
    expected = -(vehicle.drag_linear[0] * 10.0 + vehicle.drag_quadratic[0] * 10.0 ** 2)
    assert force[0, 0, 0] == pytest.approx(expected, rel=1e-9)


def test_downwash_is_confined_to_the_analytic_wake_cone():
    positions = np.array([[[0.0, 0.0, 5.0], [0.3, 0.0, 7.0], [4.0, 0.0, 7.0], [0.0, 0.0, 2.5]]])
    force = downwash_force(positions)
    assert force[0, 0, 2] < 0.0
    assert force[0, 2, 2] == pytest.approx(0.0)
    assert force[0, 3, 2] == pytest.approx(0.0)


def test_tilted_receiver_feels_downwash_in_world_vertical_and_toggle_works():
    vehicle = replace(VehicleConfig(), drag_linear=(0.0, 0.0, 0.0), drag_quadratic=(0.0, 0.0, 0.0))
    state = TorchSwarmState.hover(1, 2, altitude=5.0, dtype=torch.float64)
    state.position[0, 1, 2] += 1.0
    state.quaternion[0, 0] = torch.tensor([np.cos(0.25), np.sin(0.25), 0, 0], dtype=state.position.dtype)
    commands = torch.zeros((1, 2, 4), dtype=state.position.dtype)
    commands[..., 0] = vehicle.mass_kg * 9.81 / vehicle.max_total_thrust_n
    with_wake = torch_step(state, commands, vehicle=vehicle, downwash=True)
    still_air = torch_step(state, commands, vehicle=vehicle, downwash=False)
    delta = (with_wake.velocity - still_air.velocity).numpy()
    np.testing.assert_allclose(delta[0, 0, :2], 0.0, atol=1e-12)
    assert delta[0, 0, 2] == pytest.approx(-0.72 * 0.02, rel=0.01)
    np.testing.assert_allclose(delta[0, 1], 0.0, atol=1e-12)


def test_per_world_mass_and_motor_lag_match_exponential_response():
    mass = torch.tensor([[0.8], [1.2]], dtype=torch.float64)
    lag = torch.tensor([[0.020], [0.035]], dtype=torch.float64)
    vehicle = replace(VehicleConfig(), mass_kg=mass, motor_lag_s=lag)
    state = TorchSwarmState.hover(2, 2, vehicle=vehicle, dtype=torch.float64)
    commands = torch.zeros((2, 2, 4), dtype=torch.float64)
    commands[..., 0] = 0.7
    result = torch_step(state, commands, vehicle=vehicle, downwash=False)
    target = 0.7 * vehicle.max_motor_thrust_n
    expected = target + (state.motor_thrust - target) * torch.exp(-0.02 / lag[..., None])
    torch.testing.assert_close(result.motor_thrust, expected, rtol=1e-12, atol=1e-12)
    assert (result.velocity[0, :, 2] > result.velocity[1, :, 2]).all()


def test_swept_pair_distance_catches_a_between_tick_swap():
    positions = np.array([[[[-1., 0., 2.], [1., 0., 2.]]], [[[1., 0., 2.], [-1., 0., 2.]]]])
    assert minimum_pair_distance(positions)[0] == pytest.approx(0.0)


def test_all_terrain_generators_are_deterministic_and_finite():
    for kind in TERRAIN_KINDS:
        first = make_terrain(kind, seed=1000)
        second = make_terrain(kind, seed=1000)
        assert np.array_equal(first.heights, second.heights)
        assert np.isfinite(first.heights).all()
        assert np.isfinite(first.clearance(np.array([[0.0, 0.0, 8.0]]))).all()
        assert len(first.collision_primitives(3.0)) >= len(first.fixed_obstacles)


def test_geometric_baseline_hovers_in_eight_mps_crosswind():
    state = SwarmState.hover(1, 1, altitude=5.0)
    target = state.position.copy()
    wind = np.zeros((1, 1, 3))
    wind[..., 0] = 8.0
    controller = GeometricBaseline()
    errors = []
    for _ in range(500):
        action = controller.act(state, target, wind=wind)
        state = step(state, action, wind=wind, dt=0.02, substeps=5, downwash=False)
        errors.append(np.linalg.norm(state.position - target, axis=-1).mean())
    assert state.position[0, 0, 2] > 4.7
    assert np.mean(errors[250:]) < 0.20
    assert np.linalg.norm(state.position - target) < 0.05


def test_vectorized_benchmark_reports_zero_nans():
    result = run_bench(worlds=64, drones=4, steps=20, substeps=3)
    assert result["finite"] and result["agent_steps_per_s"] > 0


def test_simulation_viewer_frame_validates():
    from swarmv2.viewer.sim_scene import SimulationScene

    scene = SimulationScene(seed=1000)
    frame = validate_frame(scene.frame(1.0))
    assert len(frame["drones"]) == 8 and len(frame["raycasts"]) == 32
    assert frame["metrics"]["physics"].startswith("6-DoF")
