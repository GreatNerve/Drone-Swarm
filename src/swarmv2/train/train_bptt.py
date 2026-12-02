"""Differentiable warm-up for the single-drone policy and its wind estimator."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from ..config import VehicleConfig
from ..device import DEVICES
from ..policy.ego_policy import EgoPolicy
from ..policy.wind_estimator import FLIGHT_HISTORY_FEATURES, WindEstimator, push_history
from ..sim.torch_physics import CONTROL_DT_S, GRAVITY, TorchSwarmState, rotation_matrix, torch_step
from .common import checkpoint_save, checkpoint_start, optimize, seed_update, setup

DEFAULT_OUTPUT = "models/v2/phase2/bptt.pt"


def build_features(state, target, integral, previous_action, agility):
    rotation = rotation_matrix(state.quaternion).transpose(-1, -2)
    gravity = state.position.new_tensor([0.0, 0.0, -1.0]).expand_as(state.position)
    relative = (rotation @ (target - state.position).unsqueeze(-1)).squeeze(-1)
    velocity = (rotation @ state.velocity.unsqueeze(-1)).squeeze(-1)
    gravity = (rotation @ gravity.unsqueeze(-1)).squeeze(-1)
    speed = 1.2 + 2.8 * agility
    agl = torch.full_like(agility, 3.0)
    return torch.cat((relative, velocity, gravity, state.angular_velocity, integral,
                      torch.zeros_like(integral), agility, speed, agl, previous_action[..., :1]), dim=-1)


def run(worlds=512, horizon=40, updates=200, lr=3e-4, seed=0, output=DEFAULT_OUTPUT,
        device="cpu", threads=2, resume=None):
    target_device = setup(seed, device, threads, worlds=worlds, horizon=horizon, updates=updates)
    if not 0.0 < lr < float("inf"):
        raise ValueError("learning rate must be positive and finite")
    output = Path(output)
    policy = EgoPolicy().to(target_device)
    estimator = WindEstimator(features=FLIGHT_HISTORY_FEATURES).to(target_device)
    parameters = [*policy.parameters(), *estimator.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    settings = {"seed": seed, "worlds": worlds, "horizon": horizon, "lr": lr}
    start = checkpoint_start(output, resume, "bptt", settings, policy, optimizer, estimator)
    if start >= updates and resume is not None:
        return Path(resume)
    nominal = VehicleConfig()
    for update in range(start, updates):
        seed_update(seed, 2, update)
        draws = torch.rand((worlds, 5), device=target_device)
        drag = 0.6 + 0.8 * draws[:, 1:2]
        vehicle = replace(nominal, mass_kg=0.8 + 0.4 * draws[:, :1], motor_lag_s=0.020 + 0.015 * draws[:, 2:3],
                          drag_linear=drag[..., None] * draws.new_tensor(nominal.drag_linear),
                          drag_quadratic=drag[..., None] * draws.new_tensor(nominal.drag_quadratic))
        state = TorchSwarmState.hover(worlds, 1, altitude=5.0, device=target_device, vehicle=vehicle)
        target = state.position + (torch.rand_like(state.position) - 0.5) * draws.new_tensor([4.0, 4.0, 1.0])
        direction = 2.0 * torch.pi * draws[:, 3:4]
        gust_direction = torch.cat((direction.cos(), direction.sin(), torch.zeros_like(direction)), dim=-1)
        gust_phase = draws[:, 4:5] * 2.0 * torch.pi
        agility = draws[:, 4:5, None]
        previous = draws.new_zeros((worlds, 1, 4))
        previous[..., :1] = (vehicle.mass_kg * GRAVITY / vehicle.max_total_thrust_n).unsqueeze(-1)
        integral = torch.zeros_like(state.position)
        history = draws.new_zeros((worlds, 1, 16, FLIGHT_HISTORY_FEATURES))
        losses = []
        for step_index in range(horizon):
            features = build_features(state, target, integral, previous, agility)
            history = push_history(history, features, previous)
            wind = (5.0 * (1.0 + torch.sin(gust_phase + 1.2 * step_index * CONTROL_DT_S)) * gust_direction)[:, None]
            estimate = estimator(history)
            features = torch.cat((features[..., :15], estimate, features[..., 18:]), dim=-1)
            previous = EgoPolicy.to_ctbr(policy.distribution(features)[0].mean)
            state = torch_step(state, previous, wind=wind, vehicle=vehicle, downwash=False)
            integral = (integral + (target - state.position) * CONTROL_DT_S).clamp(-2.0, 2.0) * (1.0 - agility)
            tracking = torch.nn.functional.smooth_l1_loss(state.position, target)
            wind_loss = torch.nn.functional.smooth_l1_loss(estimate, wind)
            stability = state.angular_velocity.square().mean()
            losses.append(0.94 ** (horizon - step_index - 1) * (tracking + 0.02 * stability + 0.2 * wind_loss))
        loss = torch.stack(losses).mean()
        optimize(loss, optimizer, parameters)
        checkpoint_save(output, "bptt", settings, update + 1, policy, optimizer, estimator, feature_dim=22)
        print(f"bptt {update + 1}/{updates} loss={loss.item():.5f}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--updates", type=int, default=200, help="total updates, including any resumed updates")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
