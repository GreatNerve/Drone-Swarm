import pytest

from swarmflow.autoscale import DEFAULT_ENVS, LARGEST, auto_envs, choose_envs

GB = 2 ** 30


def machine(per_flight, top_speed):
    return lambda envs: (top_speed * envs / (envs + 500), envs * per_flight)


@pytest.mark.parametrize("memory", [1, 6, 12, 24])
def test_it_fits_in_memory_and_grows_with_it(memory):
    picked = choose_envs(machine(0.015 * GB, 1e9), 0.8 * memory * GB)
    assert picked * 0.015 * GB <= 0.8 * memory * GB
    assert picked >= choose_envs(machine(0.015 * GB, 1e9), 0.4 * memory * GB)


def test_it_stops_when_more_flights_are_not_faster():
    assert choose_envs(lambda envs: (min(envs, 256) * 10.0, envs), 1e12) == 256


def test_it_stops_at_out_of_memory():
    assert choose_envs(lambda envs: (envs, 1.0) if envs <= 256 else None, 1e12) == 256


def test_limits():
    assert choose_envs(lambda envs: (envs, 1.0), 1e12) == LARGEST
    assert choose_envs(lambda envs: None, 1e12) > 0
    assert auto_envs("cpu") == DEFAULT_ENVS
