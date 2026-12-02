import numpy as np
import pytest
import torch

from swarmv2.config import VehicleConfig
from swarmv2.controllers.mission_baseline import MissionBaseline
from swarmv2.controllers.traffic import TrafficFollower, TrafficSensor
from swarmv2.eval.swarm import evaluate_case
from swarmv2.policy.ego_policy import EgoPolicy
from swarmv2.policy.swarm_net import SwarmPolicy
from swarmv2.sim.mission import CASES, DRONES, MissionEnv, build_mission, pair_clearance
from swarmv2.viewer.mission_scene import MissionScene
from swarmv2.viewer.scene import validate_frame


@pytest.mark.parametrize("case", CASES)
def test_mission_has_safe_spawns_for_the_full_swarm(case):
    for seed in (31, 32, 1000, 1001):
        env = MissionEnv(case, seed, worlds=32, encounter_start=True)
        assert env.state.shape == (32, DRONES)
        assert env.active.all()
        assert (env.clearance > 0.35).all()
        assert (env.peer > 0.35).all()
        assert env.targets[-1, 0] - env.targets[0, 0] > 30.0


def test_mixed_mission_has_real_reference_intercepts_and_structures():
    terrain, _, times, _, slots, encounters = build_mission("mixed", 1001)
    assert terrain.kind == "canyon"
    assert {"gate", "pillar"} <= {item["kind"] for item in terrain.fixed_obstacles}
    assert [event.kind for event in encounters] == ["crossing", "head_on"]
    for index, encounter in enumerate(encounters):
        time = times[encounter.tick]
        center = terrain.sphere_centers(time)[index]
        assert np.linalg.norm(slots[encounter.tick] - center, axis=-1).min() < 0.3
        motion = terrain.sphere_centers(time + 0.1)[index] - terrain.sphere_centers(time - 0.1)[index]
        if encounter.kind == "head_on":
            assert motion[0] < 0 and abs(motion[1]) < 1e-12
        else:
            assert abs(motion[1]) > 0.4 and abs(motion[0]) < 1e-12


def test_collision_terminates_only_the_affected_world():
    env = MissionEnv("rolling", 31, worlds=2)
    assert not env.finished
    env.state.position[0, 0] = env.state.position[0, 1]
    reward, done, info = env.step_actions(env.previous_action)
    assert done.tolist() == [True, False]
    assert info["failure"].tolist() == [True, False]
    assert not env.finished
    assert np.isfinite(reward).all()
    frozen = env.state.position[0].copy()
    reward, done, _ = env.step_actions(env.previous_action)
    assert done.tolist() == [False, False]
    np.testing.assert_array_equal(reward[0], 0.0)
    np.testing.assert_array_equal(env.state.position[0], frozen)


def test_peer_sweep_detects_swap_between_control_ticks():
    start = np.array([[[-1.0, 0, 4], [1.0, 0, 4]]])
    end = start[:, ::-1, :]
    distance = pair_clearance(start, end, VehicleConfig().radius_m)
    np.testing.assert_allclose(distance, -2.0 * VehicleConfig().radius_m)


def test_warm_start_retains_ego_actor_commands():
    ego = EgoPolicy()
    swarm = SwarmPolicy()
    swarm.warm_start(ego.state_dict())
    inputs = torch.randn(1, DRONES, 22)
    expected, _ = ego.distribution(inputs)
    actual, _ = swarm(inputs, torch.zeros(1, DRONES, 6, 10), torch.zeros(1, DRONES, 1, 9, 9),
                      torch.zeros(1, DRONES, 80), reference_velocity=torch.randn(1, DRONES, 3))
    torch.testing.assert_close(expected.mean, actual.mean)


def test_mission_viewer_uses_same_traffic_and_eight_slots_after_restart():
    scene = MissionScene("mixed", seed=1000)
    frame = validate_frame(scene.frame(0.06))
    assert frame["time"] == pytest.approx(0.06)
    assert frame["metrics"]["physics"] == "6-DoF PyTorch baseline"
    assert len(frame["drones"]) == DRONES
    reset = scene.restart(1001, DRONES, scene.formation)
    assert reset.seed == 1001
    assert validate_frame(reset.frame(0.0))["time"] == 0.0


@pytest.mark.parametrize("controller", (MissionBaseline, TrafficFollower))
def test_baseline_and_traffic_teacher_recover_through_both_mixed_mission_gates(controller):
    row = evaluate_case("mixed", 1000, controller)
    assert row["completed"]
    assert row["min_terrain_clearance_m"] > 0.0
    assert row["min_peer_clearance_m"] > 0.0
    assert row["gate_crossings"] == row["gate_crossings_required"] == 16
    assert [event["kind"] for event in row["events"]] == ["crossing", "head_on"]
    assert all(event["recovered"] for event in row["events"])


def test_adding_traffic_preserves_existing_tracks():
    env = MissionEnv("rolling", 1000)
    sensor = TrafficSensor()
    sensor.observe(env)
    env.inject_traffic("crossing_left")
    assert not sensor.observe(env)[1].any()
    env.tick += 1
    assert sensor.observe(env)[1][..., 0].any()
    env.inject_traffic("crossing_right")
    env.tick += 1
    tracked = sensor.observe(env)[1]
    assert tracked[..., 0].any()
    assert not tracked[..., 1].any()
    env.tick += 1
    assert sensor.observe(env)[1][..., 1].any()


def test_snapshot_restores_a_late_injection_and_the_extended_flight():
    env = MissionEnv("rolling", 1000)
    env.tick = len(env.times) - 2
    original_finish = env.times[-1]
    record = env.inject_traffic("head_on")
    assert env.times[-1] > original_finish
    encounter = env.encounters[-1]
    center = env.terrain.sphere_centers(env.times[encounter.tick])[0]
    lead = np.argmax(env.slots[encounter.tick, :, 0])
    np.testing.assert_allclose(center, env.slots[encounter.tick, lead])

    snapshot = env.snapshot()
    for restored in (MissionEnv("rolling", 1000), env):
        restored.restore(snapshot)
        assert restored.injections == [record]
        assert restored.encounters[-1] == encounter
        assert len(restored.terrain.traffic) == 1
        np.testing.assert_array_equal(restored.times, env.times)
