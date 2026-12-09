"""SwarmEnv: shapes, collisions, reproducible reset, finite rollouts."""
import torch

from swarmv2.controllers import GeometricController
from swarmv2.sim.env import SwarmEnv


def rollout(env, seeds, steps=3):
    obs = env.reset(seeds)
    ctrl = GeometricController(env.n_worlds, env.n_drones)
    target = obs["p"].clone()
    for _ in range(steps):
        obs, collided, done = env.step(ctrl(env.state, target))
    return obs, collided, done


def test_shapes_and_finite():
    env = SwarmEnv(2, 4, "mixed", wind_mean=(8.0, 0.0, 0.0))
    obs, collided, done = rollout(env, [5, 6])
    assert obs["p"].shape == (2, 4, 3) and obs["q"].shape == (2, 4, 4) and obs["wind"].shape == (2, 4, 3)
    assert obs["height_patch"].shape == (2, 4, 9, 9) and obs["rays"].shape == (2, 4, 5, 16)
    assert collided.shape == (2, 4) and done.shape == (2,) and not collided.any() and not done.any()
    assert all(torch.isfinite(v).all() for v in obs.values())


def test_reset_is_reproducible():
    env = SwarmEnv(2, 3, "dynamic", wind_mean=(4.0, 1.0, 0.0))
    first, _, _ = rollout(env, 7)
    first = {k: v.clone() for k, v in first.items()}
    second, _, _ = rollout(env, 7)
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_collisions_with_ground_and_neighbours():
    env = SwarmEnv(1, 4, "rolling", with_sensors=False)
    env.reset([3])
    p = env.state.p.clone()
    p[0, 0, 2] = env.terrain.height(p[:, :1, :2])[0, 0] + 0.2       # inside the 0.35 m radius of the ground
    p[0, 2] = p[0, 3] + torch.tensor([0.5, 0.0, 0.0])               # 0.5 m apart: spheres overlap
    env.state.p = p
    collided = env._update_clearance() < env.radius
    assert collided.tolist() == [[True, False, True, True]]
