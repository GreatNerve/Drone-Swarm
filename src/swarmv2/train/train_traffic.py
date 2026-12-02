"""Imitate the observation-based teacher on isolated traffic and then mixed courses."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..controllers.traffic import TrafficFollower, teacher_offsets
from ..device import DEVICES
from ..io.files import save_torch_atomic
from ..policy.traffic_planner import STAGE, TrafficPlanner
from ..seeds import TRAIN
from ..sim.mission import MISSION_WIND, MissionEnv
from ..sim.traffic_recording import read_recording
from .common import setup

TRAINING_COURSES = (("head_on", "crossing"), ("mixed",))
DEMONSTRATION_STRIDE = 4
BATCH_SIZE = 512


def demonstrate(case, seed, worlds, formation=None, schedule=None):
    env = MissionEnv(case, seed, worlds=worlds, wind_max=MISSION_WIND[case], formation=formation)
    pending = dict(schedule or {})
    collisions = 0
    observations, offsets = [], []

    def record(inputs):
        targets = teacher_offsets(inputs)
        if env.tick % DEMONSTRATION_STRIDE == 0:
            observations.append(inputs)
            offsets.append(targets)
        return targets

    follower = TrafficFollower(env, record)
    while not env.finished:
        for direction in pending.pop(env.tick, ()):
            env.inject_traffic(direction)
        _, _, info = env.step_actions(follower.act(env))
        collisions += int(info["failure"].sum())
    if pending and not collisions:
        raise ValueError(f"recording contains an injection after the end of {case}")
    print(f"demonstration {case} seed={seed} worlds={worlds} collisions={collisions} "
          f"injections={len(env.injections)} samples={sum(map(len, observations))}", flush=True)
    return observations, offsets, len(env.injections)


def fit(planner, optimizer, demonstrations, epochs, device):
    observations, offsets = demonstrations
    if not observations:
        raise ValueError("the teacher recorded no visible traffic")
    inputs = torch.from_numpy(np.concatenate(observations)).to(device)
    labels = torch.from_numpy(np.concatenate(offsets)).to(device)
    for epoch in range(epochs):
        squared_error = 0.0
        for rows in torch.randperm(len(inputs)).split(BATCH_SIZE):
            loss = torch.nn.functional.mse_loss(planner(inputs[rows]), labels[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            squared_error += loss.detach().item() * len(rows)
        if epoch == 0 or epoch == epochs - 1:
            print(f"imitation epoch={epoch + 1}/{epochs} samples={len(inputs)} "
                  f"offset_rmse_m={np.sqrt(squared_error / len(inputs)):.4f}", flush=True)


def run(output, seed=0, terrain_count=8, worlds=2, epochs=30, device="cpu", threads=2, injections=()):
    device = setup(seed, device, threads, terrain_count=terrain_count, worlds=worlds, epochs=epochs)
    if terrain_count > len(TRAIN):
        raise ValueError(f"terrain-count must be at most {len(TRAIN)}")
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a different --output for a fresh training run.")
    recordings = [read_recording(path) for path in injections]
    seeds = np.random.default_rng(seed).choice(TRAIN, terrain_count, replace=False).tolist()
    planner = TrafficPlanner().to(device)
    optimizer = torch.optim.AdamW(planner.parameters(), lr=1e-3)
    observations, offsets = [], []
    for cases in TRAINING_COURSES:
        for case in cases:
            for world_seed in seeds:
                inputs, targets, _ = demonstrate(case, world_seed, worlds)
                observations.extend(inputs)
                offsets.extend(targets)
        fit(planner, optimizer, (observations, offsets), epochs, device)
    for case, formation, schedule in recordings:
        injected = 0
        for world_seed in seeds:
            inputs, targets, count = demonstrate(case, world_seed, worlds, formation, schedule)
            if count:
                observations.extend(inputs)
                offsets.extend(targets)
                injected += count
        if not injected:
            raise ValueError(f"the teacher ended before reaching recorded traffic on {case}")
    if recordings:
        fit(planner, optimizer, (observations, offsets), epochs, device)
    save_torch_atomic({"stage": STAGE, "model": planner.state_dict(), "seed": seed,
                       "terrain_seeds": seeds, "worlds": worlds, "epochs_per_stage": epochs,
                       "traffic_recordings": recordings}, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/v2/seed-0/traffic-planner.pt"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--terrain-count", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--injections", type=Path, action="append", default=[],
                        help="Replay a viewer traffic recording on training seeds. Repeat for multiple recordings.")
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
