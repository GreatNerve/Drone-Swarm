from dataclasses import replace

import numpy as np
import pytest

from swarmflow import Config, SwarmEnv
from swarmflow.baseline import PredictiveController
from swarmflow.config import REALISTIC_SENSING
from swarmflow.curriculum import SHOWCASE_SCENARIOS, STAGES
from swarmflow.policy import OBSERVATION_KEYS, ActorCritic
from swarmflow.scenarios import SCENARIO_WORLDS, canyon_center_y
from swarmflow.train import _collect

NOISY = Config(**REALISTIC_SENSING)


@pytest.mark.parametrize("scenario,world,prefix,count", [("pillar_field", "pillars", "pillar-", 7),
                                                         ("canyon_run", "canyon", "canyon-", 48),
                                                         ("terrain_follow", "hills", None, 0)])
def test_world_scenarios_fly_their_own_world(scenario, world, prefix, count):
    env = SwarmEnv(Config(world="empty"), scenario)
    env.reset(seed=4)
    assert SCENARIO_WORLDS[scenario] == env._terrain_world() == env.snapshot()["world"] == world
    assert sum(o.name.startswith(prefix) for o in env.obstacle_list) == count if prefix else not env.obstacle_list
    assert bool(env.peaks) == (world == "hills")


def test_canyon_run_slots_stay_inside_the_walls():
    env = SwarmEnv(Config(), "canyon_run")
    env.reset(seed=0)
    walls = [o for o in env.obstacle_list if o.name.startswith("canyon-")]
    inner = 3.2 - max(o.radius for o in walls) - env.config.radius
    for t in np.linspace(0, env.config.duration, 200):
        slots = env.slots(t)
        inside = slots[:, 0] >= 2.0
        offset = np.abs(slots[inside, 1] - canyon_center_y(slots[inside, 0]))
        assert np.all(offset < inner - 0.2)
        target, velocity = env.target(t)
        derivative = (env.target(t + 1e-5)[0] - env.target(t - 1e-5)[0]) / 2e-5
        np.testing.assert_allclose(derivative, velocity, atol=1e-5)


def test_world_scenarios_are_trained_in_stage_three():
    for scenario in ("slalom", "dense", "pillar_field", "canyon_run", "terrain_follow"):
        assert scenario in SHOWCASE_SCENARIOS and scenario in STAGES[3].scenarios


def _same(a, b):
    for agent in a:
        for key in a[agent]:
            np.testing.assert_array_equal(a[agent][key], b[agent][key])


def test_clean_observations_equal_noisy_ones_without_realism():
    env = SwarmEnv(Config(), "drone_failure")
    observations, _ = env.reset(seed=1)
    controller = PredictiveController(env.config)
    for _ in range(200):
        assert env.clean_observations() is observations
        _same(env._observe(clean=True), observations)
        observations, *_ = env.step(controller(observations))


def test_clean_observations_draw_no_random_numbers_and_see_the_truth():
    plain, probed = SwarmEnv(NOISY, "crossing"), SwarmEnv(NOISY, "crossing")
    a, _ = plain.reset(seed=2)
    b, _ = probed.reset(seed=2)
    controller = PredictiveController(NOISY)
    differs = False
    for _ in range(60):
        clean = probed.clean_observations()
        probed.clean_observations()
        _same(a, b)
        slots = probed.slots()
        for i, agent in enumerate(probed.possible_agents):
            np.testing.assert_allclose(clean[agent]["self"][:3], slots[i] - probed.positions[i], atol=1e-5)
            differs |= not np.array_equal(clean[agent]["self"], b[agent]["self"])
        actions = controller(a)
        a, *_ = plain.step(actions)
        b, *_ = probed.step(actions)
    assert differs


def test_teacher_labels_from_clean_observations_while_the_student_data_is_noisy(monkeypatch):
    seen, given = [], []
    original = SwarmEnv.clean_observations

    def record(self):
        result = original(self)
        given.append(result)
        return result

    monkeypatch.setattr(SwarmEnv, "clean_observations", record)
    base = PredictiveController(NOISY)

    def teacher(observations):
        seen.append(observations)
        return base(observations)

    data, labels = {key: [] for key in OBSERVATION_KEYS}, []
    _collect(ActorCritic(), teacher, NOISY, ["crossing"], 20, np.random.default_rng(0), "cpu", data, labels)
    assert len(seen) == 20 and all(s is g for s, g in zip(seen, given))
    stored = np.concatenate(data["self"])
    taught = np.concatenate([np.stack([o[a]["self"] for a in o]) for o in seen])
    assert stored.shape == taught.shape and not np.array_equal(stored, taught)


def test_drones_sense_their_height_above_the_ground():
    from swarmflow.scenarios import ground_height
    for scenario in ("terrain_follow", "follow"):
        env = SwarmEnv(Config(), scenario)
        observations, _ = env.reset(seed=3)
        ground = ground_height(env.positions[:, 0], env.positions[:, 1], env._terrain_world(), env.peaks)
        seen = np.array([o["self"][15] for o in observations.values()])
        np.testing.assert_allclose(seen, env.positions[:, 2] - ground, atol=1e-5)


def test_safety_filter_and_reward_notice_the_ground():
    from swarmflow.baseline import SlotController
    from swarmflow.scenarios import ground_height
    from swarmflow.shield import SafetyFilter
    config = Config()
    shield = SafetyFilter(SlotController(config), config)
    rewards = []
    for height in (0.02, 1.0):
        env = SwarmEnv(config, "terrain_follow")
        env.reset(seed=3)
        x, y = env.positions[:, 0], env.positions[:, 1]
        env.positions[:, 2] = ground_height(x, y, "hills", env.peaks) + config.radius + height
        observation = env._observe()["drone_0"]
        assert (shield.predicted_gap(observation, np.zeros(3)) < shield.margin) == (height < shield.margin)
        rewards.append(env._ground_risk().max())
    assert rewards[0] > 0.5 and rewards[1] == 0


@pytest.mark.parametrize("seed", [400000, 400001, 400002])
def test_baseline_clears_hills_with_noisy_sensors(seed):
    from swarmflow.baseline import PredictiveController
    from swarmflow.config import REALISTIC_SENSING
    from swarmflow.evaluate import run_episode
    config = Config(**REALISTIC_SENSING)
    result, _ = run_episode(config, "terrain_follow", seed, PredictiveController(config))
    assert result["failure"] is None
