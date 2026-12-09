import numpy as np
import pytest

from swarmflow import Config, SwarmEnv
from swarmflow.baseline import PredictiveController
from swarmflow.evaluate import run_episode
from swarmflow.scenarios import Obstacle, formation, target_state


def _objects(scenario, seed):
    env = SwarmEnv(Config(), scenario)
    env.reset(seed=seed)
    return env, [o for o in env.obstacle_list if o.recovery]


def _arrival(obstacle):
    return (obstacle.start + obstacle.end) / 2


def test_recover_crossing_second_object_arrives_while_drones_recover():
    for seed in range(10):
        _, (first, second) = _objects("recover_crossing", seed)
        assert 1.5 - 1e-9 <= _arrival(second) - _arrival(first) <= 3.0 + 1e-9
        assert second.start < first.end


def test_popup_objects_appear_close_and_spaced():
    config = Config()
    extent = float(np.max(np.linalg.norm(formation(config.drones, config.spacing, config.geometry), axis=1)))
    for seed in range(10):
        env, objects = _objects("popup", seed)
        assert 1 <= len(objects) <= 3
        assert np.all(np.diff([o.start for o in objects]) >= 2.0 - 1e-9)
        for o in objects:
            center = target_state(o.start, "popup", config)[0] - [config.stand_off, 0, 0]
            assert 2.0 - 1e-9 <= np.linalg.norm(o.position(o.start) - center) - extent <= 3.5 + 1e-9


def test_constant_velocity_obstacle_unchanged():
    o = Obstacle("o", np.array([1., 2., 3.]), np.array([.5, -1., 0.]), .5, start=2.)
    for t in (2., 3.3, 10.):
        np.testing.assert_array_equal(o.position(t), o.origin + o.velocity * (t - o.start))
        np.testing.assert_array_equal(o.velocity_at(t), o.velocity)


def test_manoeuvring_objects_are_continuous_and_change_velocity():
    for seed in range(10):
        _, objects = _objects("manoeuvring", seed)
        assert 1 <= len(objects) <= 2
        for o in objects:
            assert 1 <= len(o.turns) <= 2 and np.all(np.diff([o.start] + [at for at, _ in o.turns]) > 0)
            for at, new in o.turns:
                np.testing.assert_allclose(o.position(at - 1e-7), o.position(at + 1e-7), atol=1e-5)
                assert not np.allclose(o.velocity_at(at - 1e-3), o.velocity_at(at + 1e-3))
                np.testing.assert_array_equal(o.velocity_at(at + 1e-3), new)
            for t in np.linspace(o.start + .01, o.end - .01, 50):
                derivative = (o.position(t + 1e-4) - o.position(t - 1e-4)) / 2e-4
                if all(abs(t - at) > 1e-3 for at, _ in o.turns):
                    np.testing.assert_allclose(derivative, o.velocity_at(t), atol=1e-6)


def test_clearance_follows_a_turn_inside_one_segment():
    # The chord of this L-shaped path stays 1 m away; the corner touches the drone.
    env = SwarmEnv(Config(drones=2), "hold")
    env.reset(seed=0)
    z = env.config.altitude
    env.obstacle_list = [Obstacle("l", np.array([-1., 0., z]), np.array([2., 2., 0.]), .3, 0., 1.,
                                  turns=((.5, np.array([2., -2., 0.])),))]
    drones = np.array([[0., 1., z], [10., 10., z]])
    assert env._clearance(drones, drones, 0., 1.)[0] < 0


def test_agile_leader_velocity_is_position_derivative():
    config = Config()
    times = np.linspace(0, config.duration, 400)
    speeds = []
    for t in times:
        position, velocity = target_state(t, "agile_leader", config)
        derivative = (target_state(t + 1e-5, "agile_leader", config)[0] -
                      target_state(t - 1e-5, "agile_leader", config)[0]) / 2e-5
        np.testing.assert_allclose(derivative, velocity, atol=1e-6)
        speeds.append(np.linalg.norm(velocity))
    assert 0.15 < min(speeds) and max(speeds) < 1.5 < 0.6 * config.max_speed
    np.testing.assert_allclose(target_state(0, "agile_leader", config)[0], [2, 0, config.altitude])


@pytest.mark.parametrize("scenario", ["recover_crossing", "popup", "manoeuvring", "agile_leader"])
def test_baseline_survives_new_scenarios(scenario):
    config = Config()
    for seed in range(2):
        result, _ = run_episode(config, scenario, seed, PredictiveController(config))
        assert result["failure"] is None
