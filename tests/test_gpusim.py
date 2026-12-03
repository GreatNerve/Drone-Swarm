import numpy as np
import pytest
import torch

from swarmflow.baseline import PredictiveController
from swarmflow.config import Config
from swarmflow.curriculum import SHOWCASE_SCENARIOS
from swarmflow.env import FAILURE_PENALTY, SwarmEnv
from swarmflow.gpusim import GpuSwarm
from swarmflow.policy import stack_observations


def _rows(array):
    """Rows sorted by distance, so ties do not depend on the sort used."""
    return array[np.lexsort((array[:, 1], array[:, 0], np.linalg.norm(array[:, :3], axis=1)))]


@pytest.mark.parametrize("scenario", SHOWCASE_SCENARIOS)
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
