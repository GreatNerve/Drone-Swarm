"""Throughput and NaN benchmark for the vectorized physics core."""
import argparse
import time

import torch

from ..config import VehicleConfig
from ..device import resolve
from .torch_physics import CONTROL_DT_S, GRAVITY, PHYSICS_SUBSTEPS, TorchSwarmState, torch_step


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def run(worlds=1024, drones=8, steps=2000, seed=0, substeps=PHYSICS_SUBSTEPS, device="cpu"):
    if min(worlds, drones, steps) < 1:
        raise ValueError("worlds, drones and steps must be positive")
    device = resolve(device)
    rng = torch.Generator().manual_seed(seed)
    vehicle = VehicleConfig()
    state = TorchSwarmState.hover(worlds, drones, altitude=8.0, device=device, vehicle=vehicle)
    state.position[..., 0] = torch.arange(drones, device=device)
    state.position[..., 2] += 0.2 * torch.arange(drones, device=device)
    actions = 0.04 * torch.randn((worlds, drones, 4), generator=rng).to(device)
    actions[..., 0] += vehicle.mass_kg * GRAVITY / vehicle.max_total_thrust_n
    wind = state.position.new_tensor([2.0, 0.0, 0.0])
    torch_step(state, actions, wind, vehicle, substeps=substeps)
    _synchronize(device)
    began = time.perf_counter()
    finite = torch.ones((), dtype=torch.bool, device=device)
    for _ in range(steps):
        state = torch_step(state, actions, wind, vehicle, dt=CONTROL_DT_S, substeps=substeps)
        for value in (state.position, state.velocity, state.quaternion, state.angular_velocity, state.motor_thrust):
            finite = finite & torch.isfinite(value).all()
    _synchronize(device)
    elapsed = time.perf_counter() - began
    agent_steps = worlds * drones * steps
    return {"worlds": worlds, "drones": drones, "steps": steps, "substeps": substeps,
            "agent_steps": agent_steps, "elapsed_s": elapsed, "agent_steps_per_s": agent_steps / elapsed,
            "finite": bool(finite.item()), "device": str(device)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m swarmv2.sim.bench")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--drones", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--substeps", type=int, default=PHYSICS_SUBSTEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    result = run(args.worlds, args.drones, args.steps, args.seed, args.substeps, args.device)
    print(f"worlds={result['worlds']} drones={result['drones']} steps={result['steps']} "
          f"substeps={result['substeps']} device={result['device']}")
    print(f"agent-steps/s: {result['agent_steps_per_s']:,.0f}")
    print(f"finite: {result['finite']}")
    return 0 if result["finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
