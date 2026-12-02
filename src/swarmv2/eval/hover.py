"""Record a seeded SE(3) crosswind-hover reference on the PyTorch dynamics."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..config import VehicleConfig
from ..controllers.geometric_baseline import GeometricBaseline
from ..io.files import write_json_atomic
from ..seeds import check
from ..sim.physics import SwarmState
from ..sim.terrain import make_terrain
from ..sim.torch_physics import TorchSwarmState, torch_step
from ..viewer.replay import REPLAY_FORMAT
from ..viewer.scene import make_terrain as terrain_payload
from .metrics import tilt_deg

DT = 0.02
SUBSTEPS = 5
TICKS = 500
WIND_MPS = (0.0, 8.0, 0.0)
RMSE_LIMIT_M = 0.20
SEEDS = range(1000, 1010)
DEFAULT_OUTPUT = Path("results/v2/crosswind_hover.json")


@torch.no_grad()
def run(seeds=SEEDS, replay_seed=1000):
    seeds = [check(seed, "validation") for seed in seeds]
    if len(set(seeds)) != len(seeds) or replay_seed not in seeds:
        raise ValueError("expected unique validation seeds including the replay seed")
    recorded = seeds.index(replay_seed)
    vehicle = VehicleConfig()
    terrains = [make_terrain("rolling", seed=seed) for seed in seeds]
    targets = np.array([[[0.0, 0.0, float(terrain.sample(0.0, 0.0)) + 3.0]] for terrain in terrains])
    offsets = np.array([np.random.default_rng(seed).uniform(-0.05, 0.05, (1, 3)) for seed in seeds])
    state = TorchSwarmState.hover(len(seeds), 1, vehicle=vehicle)
    state.position[:] = torch.as_tensor(targets + offsets, dtype=state.position.dtype)
    wind = state.position.new_tensor(WIND_MPS).reshape(1, 1, 3)
    controller = GeometricBaseline(vehicle)
    positions = np.empty((TICKS + 1, len(seeds), 3))
    finite = np.ones(len(seeds), dtype=bool)
    samples = []

    for tick in range(TICKS + 1):
        snapshot = SwarmState(state.position.numpy(), state.velocity.numpy(), state.quaternion.numpy(),
                              state.angular_velocity.numpy(), state.motor_thrust.numpy())
        positions[tick] = snapshot.position[:, 0]
        for values in (snapshot.position, snapshot.velocity, snapshot.quaternion,
                       snapshot.angular_velocity, snapshot.motor_thrust):
            finite &= np.isfinite(values).all(axis=(1, 2))
        action = None
        if tick < TICKS:
            command = controller.act(snapshot, targets, wind=wind.numpy())
            action = torch.as_tensor(command, dtype=state.position.dtype)
        samples.append({
            "time_s": round(tick * DT, 3),
            "position_m": state.position[recorded, 0].tolist(),
            "velocity_mps": state.velocity[recorded, 0].tolist(),
            "quaternion_wxyz": state.quaternion[recorded, 0].tolist(),
            "angular_velocity_rad_s": state.angular_velocity[recorded, 0].tolist(),
            "motor_thrust_n": state.motor_thrust[recorded, 0].tolist(),
            "wind_world_mps": list(WIND_MPS),
            "ctbr": action[recorded, 0].tolist() if action is not None else None,
        })
        if action is not None:
            state = torch_step(state, action, wind=wind, vehicle=vehicle, dt=DT, substeps=SUBSTEPS)

    errors = np.linalg.norm(positions - targets[:, 0], axis=-1)
    clearances = np.column_stack([terrain.clearance(positions[:, index], radius=vehicle.radius_m)
                                 for index, terrain in enumerate(terrains)])
    for tick, sample in enumerate(samples):
        sample["tilt_deg"] = float(tilt_deg(sample["quaternion_wxyz"]))
        sample["tracking_error_m"] = float(errors[tick, recorded])
        sample["terrain_clearance_m"] = float(clearances[tick, recorded])

    cases = []
    for index, seed in enumerate(seeds):
        rmse = float(np.sqrt(np.mean(errors[1:, index] ** 2)))
        clearance = float(np.min(clearances[:, index]))
        cases.append({
            "seed": seed,
            "hover_rmse_m": rmse,
            "peak_error_m": float(np.max(errors[:, index])),
            "final_error_m": float(errors[-1, index]),
            "min_sampled_terrain_clearance_m": clearance,
            "survived": bool(finite[index] and clearance > 0),
        })
    passed = all(case["survived"] and case["hover_rmse_m"] < RMSE_LIMIT_M for case in cases)
    terrain = terrains[recorded]
    return {
        "format": REPLAY_FORMAT,
        "seed": replay_seed,
        "backend": "PyTorch CPU float32",
        "controller": "SE(3) geometric baseline with true-wind feed-forward",
        "duration_s": TICKS * DT,
        "control_hz": round(1 / DT),
        "physics_hz": round(SUBSTEPS / DT),
        "ctbr_fields": ["collective_fraction", "roll_rate_rad_s", "pitch_rate_rad_s", "yaw_rate_rad_s"],
        "ctbr_timing": "Command applied from this sample to the next. The terminal sample has no command.",
        "target_position_m": targets[recorded, 0].tolist(),
        "max_motor_thrust_n": vehicle.max_motor_thrust_n,
        "drone_radius_m": vehicle.radius_m,
        "terrain": terrain_payload(terrain.heights, terrain.size_m),
        "hover_rmse_limit_m": RMSE_LIMIT_M,
        "passed": passed,
        "validation": cases,
        "samples": samples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-seed", type=int, choices=list(SEEDS), default=1000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    record = run(replay_seed=args.replay_seed)
    write_json_atomic(args.output, record, indent=None)
    for case in record["validation"]:
        print(f"seed={case['seed']} survived={case['survived']} hover_rmse_m={case['hover_rmse_m']:.5f} "
              f"min_terrain_clearance_m={case['min_sampled_terrain_clearance_m']:.4f}")
    print(f"Crosswind hover {'PASS' if record['passed'] else 'FAIL'} "
          f"({record['duration_s']:.1f} s, {WIND_MPS[1]:.1f} m/s along +Y, "
          f"RMSE limit {RMSE_LIMIT_M:.2f} m per seed)")
    samples = record["samples"]
    peak_motor = max(max(sample["motor_thrust_n"]) for sample in samples)
    peak_tilt = max(sample["tilt_deg"] for sample in samples)
    print(f"replay seed={args.replay_seed} samples={len(samples)} peak_motor_n={peak_motor:.4f} "
          f"peak_tilt_deg={peak_tilt:.2f}")
    print(f"wrote {args.output}")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
