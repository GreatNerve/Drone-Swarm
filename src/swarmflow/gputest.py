"""Quick score on the GPU simulator. The official score still comes from SwarmEnv (evaluate.py)."""
import numpy as np
import torch

from .env import SwarmEnv
from .evaluate import aggregate
from .gpusim import GpuSwarm
from .tracker import Trackers


@torch.no_grad()
def gpu_summary(model, config, scenarios, seeds, device="cuda"):
    """Fly every scenario x seed at once and return the same summary as evaluate.aggregate."""
    flights = []
    for scenario in scenarios:
        for seed in seeds:
            env = SwarmEnv(config, scenario)
            env.reset(seed=int(seed))
            flights.append(env)
    sim = GpuSwarm(config, scenarios, len(flights), seeds, device=device)
    everyone = torch.ones(len(flights), dtype=torch.bool, device=device)
    sim.reset(everyone, np.arange(len(flights)))
    start = sim._tensor(np.stack([env.positions for env in flights]))  # the same start as SwarmEnv
    move = start - sim.s["pos"]
    sim.s["pos"] = start
    for key in ("sent_pos", "heard_pos"):
        sim.s[key] = sim.s[key] + move[:, None]
    sim._floor = None
    state = torch.zeros(len(flights) * config.drones, model.memory, device=device) if model.memory else None
    positions, velocities, gaps, errors, healthy = [], [], [], [], []
    trackers = Trackers(getattr(model, "hold", 0), config.dt)
    observation = trackers(sim.observe())
    for _ in range(int(round(config.duration / config.dt))):
        raw, state = model.act_step(observation, state)
        out = sim.step(raw.tanh())
        observation = trackers(sim.observe())
        positions.append(sim.s["pos"])
        velocities.append(sim.s["vel"])
        gaps.append(out["gaps"].flatten(1))
        errors.append((out["errors"] ** 2 * out["on"]).sum(-1) / out["on"].sum(-1))
        healthy.append(out["on"] > 0)
    positions, velocities, gaps, errors, healthy = (
        torch.stack(x).double().cpu().numpy() for x in (positions, velocities, gaps, errors, healthy))
    top = 10 - config.radius
    crash = (gaps.min(-1) <= 0) | (positions[..., 2] >= top).any(-1) | (
        np.abs(positions[..., :2]) >= 60 - config.radius).any((-1, -2))
    crash |= ~np.isfinite(errors)
    rows = []
    for i, env in enumerate(flights):
        hit = np.flatnonzero(crash[:, i])
        length = int(hit[0]) + 1 if len(hit) else len(crash)
        for k in range(length if env.failed_drone is not None or env.obstacle_list else 0):
            env.positions, env.velocities = positions[k, i], velocities[k, i]
            env.steps, env.time = k + 1, (k + 1) * config.dt
            env.disabled = healthy[k, i] == 0
            env.failure = "collision" if len(hit) and k == length - 1 else None
            env._update_recovery()
        rows.append({"scenario": env.scenario, "seed": env.seed_value, "collision": bool(len(hit)),
                     "failure": "collision" if len(hit) else None,
                     "min_surface_clearance_m": float(gaps[:length, i, :].min()),
                     "slot_rmse_m": float(np.sqrt(errors[:length, i].mean())), "events": list(env.events.values())})
    return aggregate(rows)
