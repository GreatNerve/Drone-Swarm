from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from swarmflow import Config, SwarmEnv
from swarmflow.baseline import PredictiveController
from swarmflow.config import REALISTIC_SENSING, sample_sensing
from swarmflow.env import FAILURE_PENALTY
from swarmflow.evaluate import run_episode

REALISTIC = Config(gps_noise=.03, gps_bias=.1, latency=.1, packet_loss=.3)


def _rows(rel, velocity, radius, count, sensor_range):
    rows = np.zeros((count, 8), dtype=np.float32)
    distances = np.linalg.norm(rel, axis=1)
    order = np.argsort(distances, kind="stable")
    for k, j in enumerate(order[distances[order] <= sensor_range][:count]):
        rows[k] = [*rel[j], *velocity[j], radius, 1.]
    return rows


def test_default_observations_match_true_state():
    """With every realism setting at its default the drones see exact positions, as before sensing existed."""
    env = SwarmEnv(Config(), "crossing")
    observations, _ = env.reset(seed=3)
    controller, c = PredictiveController(env.config), env.config
    for _ in range(60):
        slots = env.slots()
        for i, agent in enumerate(env.possible_agents):
            others = np.arange(c.drones) != i
            own = np.concatenate((slots[i] - env.positions[i], env.velocities[i], env.target()[1], env.commands[i],
                                  env.offsets[i], [env.positions[i, 2], max(0., 1 - env.time / c.duration)]))
            np.testing.assert_array_equal(observations[agent]["self"], own.astype(np.float32))
            np.testing.assert_array_equal(observations[agent]["neighbors"], _rows(
                env.positions[others] - env.positions[i], env.velocities[others] - env.velocities[i], c.radius,
                c.neighbors, c.sensor_range))
        observations, *_ = env.step(controller(observations))


def _fly(env, steps, velocity=(.4, .2, 0.)):
    """Drone 1 flies a constant command, the others hover; returns per-step observations and true states."""
    history = [(env.last_observations, env.positions.copy(), env.velocities.copy())]
    for _ in range(steps):
        actions = {a: np.zeros(3) for a in env.agents}
        actions["drone_1"] = np.array(velocity) / env.config.max_speed
        observations, *_ = env.step(actions)
        history.append((observations, env.positions.copy(), env.velocities.copy()))
    return history


def test_latency_delays_neighbour_rows_by_whole_steps():
    env = SwarmEnv(Config(drones=2, latency=.1), "hold")
    env.reset(seed=0)
    assert env.delay == 2
    history = _fly(env, 12)
    for k in range(2, len(history)):
        observation, positions, velocities = history[k]
        _, sent_positions, sent_velocities = history[k - 2]
        row = observation["drone_0"]["neighbors"][0]
        np.testing.assert_allclose(row[:3], sent_positions[1] - positions[0], atol=1e-6)
        np.testing.assert_allclose(row[3:6], sent_velocities[1] - velocities[0], atol=1e-6)
        assert row[7] == 1


def test_lost_packets_keep_the_last_value_then_mask_the_neighbour():
    env = SwarmEnv(Config(drones=2, packet_loss=.5, stale_after=.2), "hold")
    env.reset(seed=0)
    env.sensor_rng = SimpleNamespace(random=lambda size: np.zeros(size))  # every packet is lost
    history = _fly(env, 8)
    _, start, _ = history[0]
    for k, (observation, positions, _) in enumerate(history):
        row = observation["drone_0"]["neighbors"][0]
        if k * env.config.dt <= .2 + 1e-9:
            np.testing.assert_allclose(row[:3], start[1] - positions[0], atol=1e-6)
            assert row[7] == 1
        else:
            assert not observation["drone_0"]["neighbors"][:, 7].any()


def test_physics_and_reward_use_true_positions():
    clean, noisy = SwarmEnv(Config(), "hold"), SwarmEnv(replace(REALISTIC, gps_bias=2.), "hold")
    clean.reset(seed=5)
    noisy.reset(seed=5)
    rng = np.random.default_rng(0)
    for _ in range(80):
        actions = {a: rng.uniform(-.3, .3, 3) for a in clean.agents}
        observed, reward_a, *_ = clean.step(actions)
        noisy_observed, reward_b, *_ = noisy.step(actions)
        np.testing.assert_array_equal(clean.positions, noisy.positions)
        assert reward_a == reward_b and clean.min_clearance == noisy.min_clearance
    assert not np.array_equal(observed["drone_0"]["self"], noisy_observed["drone_0"]["self"])


def test_gps_estimate_is_shared_by_own_view_and_broadcast():
    env = SwarmEnv(Config(drones=2, gps_bias=.3), "hold")
    observations, _ = env.reset(seed=1)
    estimate = env.positions + env.gps_offset
    np.testing.assert_allclose(observations["drone_0"]["self"][:3], env.slots()[0] - estimate[0], atol=1e-6)
    np.testing.assert_allclose(observations["drone_0"]["neighbors"][0, :3], estimate[1] - estimate[0], atol=1e-6)


def _until_failure(config=Config()):
    env = SwarmEnv(config, "drone_failure")
    observations, _ = env.reset(seed=2)
    controller = PredictiveController(config)
    while not env.disabled.any():
        observations, *_ = env.step(controller(observations))
    return env, observations, controller


def test_failed_drone_ignores_actions_and_becomes_an_object():
    env, observations, _ = _until_failure()
    f, c = env.failed_drone, env.config
    assert 4 <= env.failure_time <= 8 and np.linalg.norm(env.drift) <= .15 + 1e-9
    observations, reward, *_ = env.step({a: np.ones(3) for a in env.agents})
    np.testing.assert_allclose(env.commands[f], env.drift)
    assert reward[f"drone_{f}"] == 0.0
    healthy = next(i for i in range(c.drones) if i != f)
    rel = env.positions[f] - env.positions[healthy]
    neighbours = observations[f"drone_{healthy}"]["neighbors"]
    objects = observations[f"drone_{healthy}"]["obstacles"]
    assert neighbours[:, 7].sum() == c.drones - 2
    assert not np.any(np.all(np.isclose(neighbours[:, :3], rel, atol=1e-5), axis=1))
    match = np.all(np.isclose(objects[:, :3], rel, atol=1e-5), axis=1)
    assert match.sum() == 1 and objects[match][0, 6] == pytest.approx(c.radius)


def test_hitting_the_failed_drone_penalises_only_the_healthy_drone():
    env, _, _ = _until_failure(Config(drones=3))
    f = env.failed_drone
    healthy = (f + 1) % 3
    env.positions[healthy] = env.positions[f] + np.array([.2, 0, 0])
    _, reward, terminated, *_ = env.step({a: np.zeros(3) for a in env.agents})
    assert all(terminated.values()) and env.failure == "collision"
    assert reward[f"drone_{f}"] == 0.0 and reward[f"drone_{healthy}"] < -FAILURE_PENALTY + 1
    assert env.summary()["failed_drone"] == f


def test_baseline_flies_around_the_failed_drone_and_recovers():
    result, _ = run_episode(Config(), "drone_failure", 3, PredictiveController(Config()))
    assert result["failure"] is None and result["failed_drone"] is not None
    (event,) = result["events"]
    assert event["name"] == "drone-failure" and event["recovery_s"] is not None
    assert event["clear_s"] > event["start_s"]


def test_capture_restore_round_trips_sensing_buffers_and_failure():
    env, observations, controller = _until_failure(replace(REALISTIC, drones=4))
    state = env.capture_state()

    def run():
        obs, frames = env.last_observations, []
        for _ in range(15):
            obs, reward, *_ = env.step(controller(obs))
            frames.append((obs, reward, env.positions.copy()))
        return frames

    first = run()
    env.restore_state(state)
    assert env.disabled[env.failed_drone]
    for (a, ra, pa), (b, rb, pb) in zip(first, run()):
        np.testing.assert_array_equal(pa, pb)
        assert ra == rb
        for agent in a:
            for key in a[agent]:
                np.testing.assert_array_equal(a[agent][key], b[agent][key])


def test_sensing_randomization_mixes_clean_and_scaled_episodes():
    rng = np.random.default_rng(0)
    assert sample_sensing(rng, 0) == {}
    draws = [sample_sensing(rng, 1.5) for _ in range(400)]
    assert 0.15 < sum(not d for d in draws) / len(draws) < 0.35
    for draw in filter(None, draws):
        assert all(0 <= draw[k] <= 1.5 * v for k, v in REALISTIC_SENSING.items())
        Config(**draw)
