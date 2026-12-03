from dataclasses import replace

import numpy as np
import pytest
import torch

from swarmflow.baseline import PredictiveController
from swarmflow.config import Config, REALISTIC_SENSING
from swarmflow.curriculum import SHOWCASE_SCENARIOS
from swarmflow.scenarios import PRACTICE_SCENARIOS
from swarmflow.env import FAILURE_PENALTY, SwarmEnv
from swarmflow.gpusim import GpuSwarm, limit_blame, practice_shares
from swarmflow.policy import stack_observations


def _rows(array):
    """Rows sorted by distance, so ties do not depend on the sort used."""
    distance, flat = np.linalg.norm(array[:, :3], axis=1).round(2), array[:, :2].round(2)
    return array[np.lexsort((flat[:, 1], flat[:, 0], distance))]


@pytest.mark.parametrize("scenario", SHOWCASE_SCENARIOS + PRACTICE_SCENARIOS)
def test_matches_the_real_environment(scenario):
    config, seed = Config(), 12
    env = SwarmEnv(config, scenario)
    observations, _ = env.reset(seed=seed)
    sim = GpuSwarm(config, [scenario], 2, [seed], dtype=torch.float64)
    sim.s["pos"][:] = torch.as_tensor(env.positions)
    sim.s["sent_pos"][:] = torch.as_tensor(env.positions)
    sim.s["heard_pos"][:] = torch.as_tensor(env.positions)
    controller, rng = PredictiveController(config), np.random.default_rng(0)
    for step in range(480):
        ours = {k: v.numpy()[config.drones:] for k, v in sim.observe().items()}
        real = stack_observations(observations)
        np.testing.assert_allclose(ours["self"], real["self"], atol=1e-4)
        for key in ("neighbors", "obstacles"):
            for i in range(config.drones):
                np.testing.assert_allclose(_rows(ours[key][i]), _rows(real[key][i]), atol=1e-4, err_msg=f"{key} {step}")
        actions = {a: np.clip(controller.action(o) + rng.normal(0, 0.05, 3), -1, 1) if step % 8 == 0 else last[a]
                   for a, o in observations.items()}
        last = actions
        observations, reward, *_ = env.step(actions)
        result = sim.step(torch.as_tensor(np.tile(np.array(list(actions.values())), (2, 1))))
        expected = np.array(list(reward.values())) + FAILURE_PENALTY * (env.culprits & ~env.disabled) * bool(env.failure)
        np.testing.assert_allclose(result["reward"][1].numpy(), expected, atol=1e-6, err_msg=str(step))
        np.testing.assert_allclose(sim.s["pos"][1].numpy(), env.positions, atol=1e-9)
        if not env.agents:
            break
    assert step > 100


def test_a_crash_sends_a_gradient_back_to_earlier_actions():
    sim = GpuSwarm(Config(), ["crossing"], 8, range(8), dtype=torch.float64)
    actions, closest = [], []
    for _ in range(200):
        own = sim.observe()["self"].detach()
        action = ((own[:, 6:9] + 1.8 * own[:, :3]) / 3).clamp(-1, 1).requires_grad_()
        actions.append(action)
        closest.append(sim.step(action)["gaps"][..., 1])
    gaps = torch.stack(closest)
    step = int(gaps.amin((1, 2)).argmin())
    gaps.amin((1, 2))[step].backward()
    assert gaps.min() < 0
    assert actions[step - 20].grad.abs().sum() > 0
    assert all(torch.isfinite(a.grad).all() for a in actions[:step])


def test_realistic_sensing_matches_in_distribution():
    sim = GpuSwarm(Config(), ["hold"], 256, range(4), sensing=1.5)
    for _ in range(30):
        sim.step(torch.zeros(256 * 8, 3))
    noisy = sim.sense["gps_bias"] > 0
    assert 0.6 < noisy.float().mean() < 0.9
    spread = sim.s["bias"][noisy].std() / sim.sense["gps_bias"][noisy].pow(2).mean().sqrt()
    assert 0.8 < spread < 1.2
    assert sim.delay.max() <= 3
    assert torch.isfinite(sim.observe()["neighbors"]).all()


@pytest.mark.parametrize("scenario", ["drone_failure", "multi_crossing", "terrain_follow"])
def test_clean_view_matches_the_real_environment_under_noise(scenario):
    config, seed = replace(Config(), **REALISTIC_SENSING), 12
    env = SwarmEnv(config, scenario)
    observations, _ = env.reset(seed=seed)
    sim = GpuSwarm(Config(), [scenario], 1, [seed], sensing=1.5, dtype=torch.float64)
    sim.s["pos"][:] = torch.as_tensor(env.positions)
    controller = PredictiveController(config)
    for step in range(300):
        before = sim.generator.get_state()
        ours = {k: v.numpy() for k, v in sim.observe(clean=True).items()}
        assert torch.equal(before, sim.generator.get_state())
        real = stack_observations(env.clean_observations())
        np.testing.assert_allclose(ours["self"], real["self"], atol=1e-4)
        for key in ("neighbors", "obstacles"):
            for i in range(config.drones):
                np.testing.assert_allclose(_rows(ours[key][i]), _rows(real[key][i]), atol=1e-4, err_msg=f"{key} {step}")
        if step % 8 == 0:
            actions = {a: controller.action(o) for a, o in env.clean_observations().items()}
        observations, *_ = env.step(actions)
        sim.step(torch.as_tensor(np.array(list(actions.values()))))
        if not env.agents:
            break
    assert step > 100


def test_a_saved_moment_restores_exactly_in_another_flight():
    sim = GpuSwarm(Config(), ["crossing", "terrain_follow", "drone_failure"], 6, range(4), sensing=1.5, seed=3)
    for _ in range(130):
        sim.step(torch.zeros(48, 3))
    sim.detach()
    moment = sim.moment(torch.tensor([4]))
    actions = [torch.rand(8, 3) * 0.6 - 0.3 for _ in range(40)]
    sim.detach()
    sim.restore(torch.tensor([1]), moment)
    for key, value in sim.s.items():
        torch.testing.assert_close(value[1], value[4], msg=key)
    for action in actions:
        out = sim.step(torch.cat([action] * 6))
        torch.testing.assert_close(out["reward"][1], out["reward"][4])
        torch.testing.assert_close(out["gaps"][1], out["gaps"][4])
    torch.testing.assert_close(sim.s["pos"][1], sim.s["pos"][4])
    torch.testing.assert_close(sim.delay[1], sim.delay[4])


def test_flight_types_that_crash_more_are_practised_more_and_none_is_dropped():
    sim = GpuSwarm(Config(), ["hold", "crossing", "head_on"], 4, range(5))
    shares = practice_shares(np.array([0.0, 0.0, 0.5]), focus=0.5)
    assert shares.sum() == pytest.approx(1.0) and shares.min() >= 0.5 / 3 and shares.argmax() == 2
    np.testing.assert_allclose(practice_shares(np.zeros(3), focus=0.5), 1 / 3)
    sim.shares = np.array([0.0, 1.0, 0.0])
    sim.reset(torch.ones(4, dtype=torch.bool))
    assert sim.scenario().tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize("keep,reaches", [(1.0, True), (0.0, False)])
def test_fade_controls_how_far_back_blame_reaches(keep, reaches):
    sim = GpuSwarm(Config(), ["hold"], 1, [0])
    first = torch.zeros(8, 3, requires_grad=True)
    sim.step(first)
    sim.fade(keep)
    sim.step(torch.zeros(8, 3))["errors"].sum().backward()
    assert (first.grad is not None and bool(first.grad.abs().sum() > 0)) is reaches


def test_one_exploding_flight_cannot_drown_the_others():
    pos, vel = (torch.zeros(3, 8, 3, requires_grad=True) for _ in range(2))
    memory = torch.zeros(24, 4, requires_grad=True)
    a, b, c = limit_blame(2.0, 3, pos, vel, memory)
    assert torch.equal(a, pos) and torch.equal(c, memory)
    size = torch.tensor([0.001, 1e6, float("nan")])[:, None, None]
    (a * size).sum().add((b * size).sum() * 2).add((c.view(3, 8, 4) * size).sum()).backward()
    total = sum(g.reshape(3, -1).pow(2).sum(1) for g in (pos.grad, vel.grad, memory.grad)).sqrt()
    assert pos.grad[0].allclose(torch.tensor(0.001))  # a calm flight keeps its signal
    assert total[1].item() == pytest.approx(2.0, rel=1e-4)  # an exploding one keeps only its direction
    assert vel.grad[1].allclose(2 * pos.grad[1]) and memory.grad.view(3, 8, 4)[1].allclose(pos.grad[1, :1, :1])
    assert total[2] == 0  # and a broken one is ignored


def test_less_care_only_shrinks_the_safety_distances():
    rewards = []
    for care in (1.0, 0.3):
        sim = GpuSwarm(Config(), ["crossing"], 4, range(4), care=care)
        for _ in range(200):
            own = sim.observe()["self"]
            out = sim.step(((own[:, 6:9] + 1.8 * own[:, :3]) / 3).clamp(-1, 1))
            rewards.append(out["reward"].sum().item())
    assert sum(rewards[200:]) > sum(rewards[:200])
