"""Throughput benchmark: SwarmEnv + geometric baseline at 1,024 worlds x 8 drones (CPU, and CUDA when present)."""
import time

import torch

from swarmv2.config import SensorConfig
from swarmv2.gates.phase1 import throughput
from swarmv2.sim import sensors
from swarmv2.sim.terrain import make_terrain


def raycast_ms(device="cpu", n_worlds=1024, n_drones=8, repeats=3):
    terrain = make_terrain("mixed", range(2000, 2000 + n_worlds), device=device)
    pos = torch.zeros(n_worlds, n_drones, 3, device=device)
    pos[..., 0] = torch.linspace(-2, 2, n_drones, device=device)
    pos[..., 2] = terrain.height(pos[..., :2]) + 3.0
    yaw = torch.zeros(n_worlds, n_drones, device=device)
    sensors.raycast(terrain, pos, yaw, SensorConfig())
    sync = torch.cuda.synchronize if torch.device(device).type == "cuda" else (lambda: None)
    sync()
    began = time.perf_counter()
    for _ in range(repeats):
        sensors.raycast(terrain, pos, yaw, SensorConfig())
    sync()
    return round(1000 * (time.perf_counter() - began) / repeats, 1)


def run(n_worlds=1024, n_drones=8, steps=30, devices=None):
    devices = devices or (["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    return [{**throughput(device, n_worlds, n_drones, steps), "raycast_ms": raycast_ms(device, n_worlds, n_drones)}
            for device in devices]
