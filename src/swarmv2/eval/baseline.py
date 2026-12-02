"""Validate eight-drone cooperative courses with the classical baseline."""
import argparse
from pathlib import Path

import numpy as np

from ..controllers.baseline_flight import COURSES, BaselineFlight
from ..geometry import minimum_pair_distance
from ..io.files import write_json_atomic
from ..seeds import check
from ..sim.aerodynamics import downwash_force

SEEDS = range(1000, 1010)
DRONES = 8
RMSE_HOVER_M = 0.20
RMSE_TRACK_M = 0.50
TERMINAL_ERROR_M = 0.35


def gate_crossings(positions, terrain, radius):
    """Count drones crossing each actual gate opening rather than going above or around it."""
    start, end = positions[:-1], positions[1:]
    dx = end[..., 0] - start[..., 0]
    crossed = 0
    for gate in terrain.fixed_obstacles:
        if gate["kind"] != "gate":
            continue
        fraction = (gate["x"] - start[..., 0]) / np.where(dx > 0, dx, 1.0)
        point = start + fraction[..., None] * (end - start)
        fits = ((dx > 0) & (fraction > 0) & (fraction <= 1)
                & (np.abs(point[..., 1] - gate["y"]) + radius < (gate["width"] - gate["post"]) / 2)
                & (point[..., 2] - radius > gate["base"])
                & (point[..., 2] + radius < gate["base"] + gate["height"]))
        crossed += int(fits.any(axis=0).sum())
    return crossed


def run_course(name, seeds=SEEDS):
    seeds = tuple(check(seed, "validation") for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected at least one unique validation seed")
    flight = BaselineFlight(name, seeds, DRONES)
    trajectory = np.empty_like(flight.slots)
    finite = np.ones(len(seeds), dtype=bool)
    trajectory[0] = flight.state.position
    while not flight.finished:
        flight.advance()
        state = flight.state
        trajectory[flight.tick] = state.position
        for values in (state.position, state.velocity, state.quaternion, state.angular_velocity, state.motor_thrust):
            finite &= np.isfinite(values).all(axis=(1, 2))

    error = np.linalg.norm(trajectory - flight.slots, axis=-1)
    rmse = np.sqrt(np.mean(error[1:] ** 2, axis=(0, 2)))
    terminal_error = error[-1].max(axis=-1)
    pair_gap = minimum_pair_distance(trajectory)
    radius = flight.vehicle.radius_m
    hover = name in ("crosswind_hover", "stacked_hover")
    results = []
    for index, seed in enumerate(seeds):
        route = trajectory[:, index]
        terrain = flight.terrains[index]
        clearance = float(terrain.swept_clearance(route, flight.times, radius).min())
        survived = bool(finite[index] and clearance > 0.0 and pair_gap[index] > 2 * radius)
        report = {
            "seed": seed, "survived": survived, "finite": bool(finite[index]), "slot_rmse_m": float(rmse[index]),
            "terminal_max_slot_error_m": float(terminal_error[index]), "min_terrain_clearance_m": clearance,
            "min_pair_center_distance_m": float(pair_gap[index]),
        }
        completed = bool(terminal_error[index] < TERMINAL_ERROR_M)
        if not hover:
            planned = flight.targets[-1, index, 0] - flight.targets[0, index, 0]
            covered = (route[-1, :, 0].mean() - route[0, :, 0].mean()) / planned
            report["route_progress"] = float(covered)
            completed &= bool(covered >= 0.95)
        if name == "gates":
            report["gate_crossings"] = gate_crossings(route, terrain, radius)
            completed &= report["gate_crossings"] == DRONES * len(terrain.fixed_obstacles)
        if name == "stacked_hover":
            report["peak_downwash_n"] = float(-downwash_force(route)[..., 2].min())
            report["max_vertical_dip_m"] = float(np.maximum(flight.slots[:, index, :, 2] - route[..., 2], 0).max())
            completed &= report["peak_downwash_n"] > 0.3 and report["max_vertical_dip_m"] < 0.5
        report["passed"] = survived and completed and bool(
            rmse[index] < (RMSE_HOVER_M if hover else RMSE_TRACK_M))
        results.append(report)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=COURSES, default=COURSES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", type=Path, default=Path("results/v2/baseline_suite.json"))
    args = parser.parse_args(argv)
    cases = {}
    for case in args.cases:
        rows = cases[case] = run_course(case, args.seeds)
        print(f"{case}: {sum(row['passed'] for row in rows)}/{len(rows)} passed, "
              f"worst RMSE {max(row['slot_rmse_m'] for row in rows):.4f} m, "
              f"min terrain {min(row['min_terrain_clearance_m'] for row in rows):.4f} m, "
              f"min pair {min(row['min_pair_center_distance_m'] for row in rows):.4f} m", flush=True)
        for row in rows:
            if not row["passed"]:
                print(f"  FAILED {row}", flush=True)
    passed = all(row["passed"] for rows in cases.values() for row in rows)
    write_json_atomic(args.output, {
        "controller": "SE(3) geometric baseline with true-wind feed-forward",
        "routing": "scripted cooperative courses, with geometry-based height references in moving traffic",
        "drones": DRONES, "thresholds": {"hover_rmse_m": RMSE_HOVER_M, "track_rmse_m": RMSE_TRACK_M,
                                        "terminal_slot_error_m": TERMINAL_ERROR_M},
        "passed": passed, "cases": cases,
    })
    print(f"wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
