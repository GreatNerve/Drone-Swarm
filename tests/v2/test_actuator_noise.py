import torch

from swarmv2.sim.env import SwarmEnv


def _fly(noise, steps=25):
    env = SwarmEnv(2, 4, actuator_noise=noise, with_sensors=False)
    env.reset(7)
    hover = env.state.thrust.sum(-1, keepdim=True)
    action = torch.cat((hover, torch.zeros(2, 4, 3)), -1)
    for _ in range(steps):
        env.step(action)
    return env


def test_zero_noise_is_unchanged_and_bias_spreads_drones():
    clean = _fly((0.0, 0.0, 0.0))
    assert torch.all(clean.thrust_gain == 1.0)
    noisy = _fly((0.05, 0.03, 0.05))
    assert noisy.thrust_gain.std() > 0.01
    dz = (noisy.state.p - clean.state.p)[..., 2]
    assert dz.abs().max() > 1e-3
