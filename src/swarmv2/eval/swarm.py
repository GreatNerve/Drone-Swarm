"""Evaluate eight-drone controllers on the same validation missions."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..controllers.mission_baseline import MissionBaseline
from ..controllers.traffic import TrafficFollower
from ..device import DEVICES, resolve
from ..io.files import write_json_atomic
from ..policy.inference import SwarmController, load_swarm
from ..policy.traffic_planner import load_planner
from ..seeds import check
from ..sim.mission import CASES, DRONES, MISSION_WIND, TRAFFIC_CASES, MissionEnv
from ..sim.traffic_recording import read_recording
from ..sim.torch_physics import CONTROL_DT_S
from .baseline import gate_crossings

FINISH_ERROR_M = 0.65
RECOVERY_LIMIT_S = 3.5


def recovery_events(env, rmse):
    events = []
    stable = round(0.5 / CONTROL_DT_S)
    max_delay = round(RECOVERY_LIMIT_S / CONTROL_DT_S)
    for encounter in env.encounters:
        if encounter.tick >= len(rmse):
            events.append({"kind": encounter.kind, "reached": False, "recovered": False, "recovery_s": None})
            continue
        start = encounter.last_tick
        search = rmse[start:start + max_delay + stable] < FINISH_ERROR_M
        delay = next((index for index in range(min(len(search) - stable, max_delay) + 1)
                      if search[index:index + stable].all()), None)
        events.append({"kind": encounter.kind, "reached": True, "recovered": delay is not None,
                       "recovery_s": None if delay is None else delay * CONTROL_DT_S})
    return events


def evaluate_case(case, seed, make_controller, *, formation=None, schedule=None):
    seed = check(seed, "validation")
    env = MissionEnv(case, seed, wind_max=MISSION_WIND[case], formation=formation)
    pending = dict(schedule or {})
    controller = make_controller(env)
    terrain_gap, peer_gap = float(env.clearance.min()), float(env.peer.min())
    positions, tracking = [env.state.position[0]], [np.linalg.norm(env.state.position[0] - env.slots[0], axis=-1)]
    collided = False
    while not env.finished:
        for direction in pending.pop(env.tick, ()):
            env.inject_traffic(direction)
        _, _, info = env.step_actions(controller.act(env))
        collided |= bool(info["failure"][0])
        terrain_gap = min(terrain_gap, float(info["terrain_clearance"].min()))
        peer_gap = min(peer_gap, float(info["peer_clearance"].min()))
        positions.append(env.state.position[0])
        tracking.append(info["track"][0])
    positions, tracking = np.asarray(positions), np.asarray(tracking)
    progress = (positions[-1, :, 0].mean() - positions[0, :, 0].mean()) / (env.targets[-1, 0] - env.targets[0, 0])
    final_error = float(tracking[-1].max())
    gates = sum(obstacle["kind"] == "gate" for obstacle in env.terrain.fixed_obstacles) * DRONES
    gate_count = gate_crossings(positions, env.terrain, env.vehicle.radius_m)
    events = recovery_events(env, np.sqrt((tracking ** 2).mean(axis=-1)))
    return {
        "case": case, "seed": seed, "survived": not collided,
        "completed": not collided and not pending and progress >= 0.95 and final_error < FINISH_ERROR_M
                     and gates == gate_count,
        "slot_rmse_m": float(np.sqrt((tracking[1:] ** 2).mean())), "final_max_slot_error_m": final_error,
        "course_progress": float(progress), "min_terrain_clearance_m": terrain_gap, "min_peer_clearance_m": peer_gap,
        "gate_crossings": gate_count, "gate_crossings_required": gates, "elapsed_sim_s": env.time_s, "events": events,
        **({"injections": env.injections} if schedule else {}),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--controller", choices=("learned", "baseline", "traffic-teacher", "traffic-planner"),
                        default="learned")
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=(1000, 1001, 1002))
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--injections", type=Path, help="Replay a traffic recording on the selected validation seeds.")
    args = parser.parse_args(argv)
    try:
        seeds = tuple(check(seed, "validation") for seed in args.seeds)
        formation, schedule = None, None
        cases = args.cases or (TRAFFIC_CASES if args.controller.startswith("traffic-") else CASES)
        if args.injections:
            if args.controller == "baseline":
                raise ValueError("recorded traffic requires a controller that observes traffic during flight")
            case, formation, schedule = read_recording(args.injections)
            if args.cases and args.cases != [case]:
                raise ValueError(f"traffic recording is for {case}. Use --cases {case}.")
            cases = (case,)
        if len(set(seeds)) != len(seeds) or len(set(cases)) != len(cases):
            raise ValueError("evaluation cases and seeds must be unique")
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        uses_checkpoint = args.controller in ("learned", "traffic-planner")
        if uses_checkpoint:
            if args.checkpoint is None:
                raise ValueError(f"{args.controller} evaluation requires a checkpoint")
            device = resolve(args.device)
            suffix = f"-{args.injections.stem}" if args.injections else ""
            default_output = args.checkpoint.with_name(f"{args.checkpoint.stem}{suffix}-validation.json")
        else:
            default_output = Path(f"results/v2/swarm-{args.controller}-validation.json")

        if args.controller == "learned":
            policy, wind = load_swarm(args.checkpoint, device)

            def make_controller(_env):
                return SwarmController(policy, wind, device)

        elif args.controller == "traffic-planner":
            planner = load_planner(args.checkpoint, device)
            make_controller = partial(TrafficFollower, planner=planner.offsets)
        elif args.controller == "traffic-teacher":
            make_controller = TrafficFollower
        else:
            make_controller = MissionBaseline
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    rows = []
    for case in cases:
        for seed in seeds:
            row = evaluate_case(case, seed, make_controller, formation=formation, schedule=schedule)
            rows.append(row)
            print(f"{case} seed={seed} survived={row['survived']} completed={row['completed']} "
                  f"progress={row['course_progress']:.2f} slot_RMSE={row['slot_rmse_m']:.3f}m", flush=True)
    success = sum(row["completed"] for row in rows)
    print(f"{success}/{len(rows)} complete, {sum(row['survived'] for row in rows)}/{len(rows)} survived")
    output = args.output or default_output
    checkpoint = str(args.checkpoint) if uses_checkpoint else None
    write_json_atomic(output, {"controller": args.controller, "checkpoint": checkpoint, "drones": DRONES,
                               "completed": success, "seeds": list(seeds), "episodes": rows})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
