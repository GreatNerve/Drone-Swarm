import numpy as np
import pytest

from swarmv2.policy.features import EGO_FEATURE_NAMES, ego_features, neighbor_features
from swarmv2.policy.formation import formation_offsets, smooth_morph
from swarmv2.policy.wind_estimator import SlidingWindow
from swarmv2.sim.physics import SwarmState
from swarmv2.train.curriculum import STAGES, advance, gate_passed, stage_spec
from swarmv2.train.swarm_env import SwarmEnv, SwarmEnvConfig


def test_ego_and_neighbor_feature_contracts():
    state = SwarmState.hover(2, 4, altitude=4.0)
    target = state.position.copy()
    target[..., 0] += 2.0
    features = ego_features(state, target, np.zeros_like(state.velocity), np.zeros_like(state.position),
                            np.zeros_like(state.position))
    assert features.shape == (2, 4, len(EGO_FEATURE_NAMES)) == (2, 4, 22)
    neighbors = neighbor_features(state.position, state.velocity, top_k=3)
    assert neighbors.shape == (2, 4, 3, 10)
    assert np.all(neighbors[..., -1] >= 0.0) and np.all(neighbors[..., -1] <= 1.0)


def test_sliding_window_and_formation_morph():
    window = SlidingWindow(history=4, features=9)
    for index in range(6):
        history = window.update(np.full((2, 3, 9), index, dtype=np.float32))
    assert history.shape == (2, 3, 4, 9) and history[0, 0, -1, 0] == 5
    old = formation_offsets("DIAMOND", 8, 1.2)
    new = formation_offsets("COLUMN", 8, 1.2)
    assert np.allclose(smooth_morph(old, new, 0.0), old)
    assert np.allclose(smooth_morph(old, new, 1.0), new)


def test_curriculum_gates_and_resume_state(tmp_path):
    spec = stage_spec("3.1")
    assert gate_passed(spec, 0.99, 0.2)
    assert not gate_passed(spec, 0.5, 0.2)
    state = {"stage": "3.1", "completed": [], "metrics": {}}
    advanced, passed = advance(state, "3.1", 0.99, 0.2)
    assert passed and advanced["stage"] == "3.2" and "3.1" in advanced["completed"]


def test_swarm_environment_shapes_and_reward():
    env = SwarmEnv(SwarmEnvConfig(worlds=2, drones=4, duration_s=0.2, ray_sensors=True))
    observation = env.reset()
    assert observation["ego"].shape == (2, 4, 22)
    assert observation["neighbors"].shape == (2, 4, 4, 10)
    assert observation["ray_clearances"].shape == (2, 4, 80)
    action = np.zeros((2, 4, 4))
    action[..., 0] = 0.41
    next_observation, reward, done, info = env.step_actions(action)
    assert reward.shape == done.shape == (2, 4) and np.isfinite(reward).all()


def test_torch_policy_modules_have_expected_shapes():
    torch = pytest.importorskip("torch")
    from swarmv2.policy.ego_policy import EgoPolicy
    from swarmv2.policy.swarm_net import SwarmPolicy
    from swarmv2.policy.wind_estimator import WindEstimator

    ego = EgoPolicy()
    action, unit, log_prob, value = ego.act(torch.zeros(2, 3, 22))
    assert action.shape == unit.shape == (2, 3, 4) and log_prob.shape == value.shape == (2, 3)
    swarm = SwarmPolicy()
    distribution, value = swarm(torch.zeros(2, 3, 22), torch.zeros(2, 3, 6, 10),
                                torch.zeros(2, 3, 1, 9, 9), torch.zeros(2, 3, 80))
    assert distribution.sample().shape == (2, 3, 4) and value.shape == (2, 3)
    wind = WindEstimator()(torch.zeros(2, 3, 16, 9))
    assert wind.shape == (2, 3, 3)
