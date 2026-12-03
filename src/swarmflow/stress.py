"""Situations that are not part of the training score. Run: python -m swarmflow.stress controller model.pt [...] --seeds 12

These exact flights are never used for training (practice flies other objects from above and over hills), and some are harder than any drone can survive: judge a model against
the controller on the same flights.
"""
import argparse
from dataclasses import replace

import numpy as np

from .config import REALISTIC_SENSING, Config
from .env import SwarmEnv
from .evaluate import make_controller
from .parallel import Pool, resolve_workers
from .scenarios import Obstacle, crossing, target_state

SEED_START = 900_000


def _object(env, rng, name, time, speed=1.6, radius=0.7, angle=None):
    angle = float(rng.uniform(-np.pi, np.pi)) if angle is None else angle
    env.obstacle_list.append(crossing(env.config, time, name, speed, radius, angle, env.scenario))


def fast_object(env, rng):
    _object(env, rng, "fast", float(rng.uniform(3, 6)), float(rng.uniform(2.6, 3.2)))


def big_object(env, rng):
    _object(env, rng, "big", float(rng.uniform(3, 6)), 1.3, float(rng.uniform(1.0, 1.3)))


def tiny_fast_object(env, rng):
    _object(env, rng, "tiny", float(rng.uniform(3, 6)), 2.5, 0.2)


def surrounded(env, rng):
    start, turn = float(rng.uniform(3, 6)), float(rng.uniform(0, 2 * np.pi))
    for k in range(4):
        _object(env, rng, f"ring-{k}", start, 1.4, 0.5, turn + k * np.pi / 2)


def stream(env, rng):
    for k in range(7):
        _object(env, rng, f"stream-{k}", 3.0 + 2.2 * k + float(rng.uniform(0, 0.8)), float(rng.uniform(1.3, 1.9)))


def from_behind(env, rng):
    _object(env, rng, "behind", float(rng.uniform(3, 6)), 1.2, 0.6, float(rng.uniform(-0.2, 0.2)))


def from_above(env, rng):
    arrival = float(rng.uniform(6, 10))
    target, velocity = target_state(arrival, env.scenario, env.config)
    centre = target - np.array([env.config.stand_off, 0, 0]) + np.append(rng.uniform(-0.6, 0.6, 2), 0)
    fall = velocity + np.array([0, 0, -1.2])
    env.obstacle_list.append(Obstacle("above", centre - 4 * fall, fall, 0.6, arrival - 4, arrival + 4, True))


def failure_and_object(env, rng):
    env.failed_drone, env.failure_time = int(rng.integers(env.config.drones)), float(rng.uniform(4, 6))
    _object(env, rng, "during-failure", env.failure_time - 1.0)


def object_in_gust(env, rng):
    _object(env, rng, "gust", float(rng.uniform(4.5, 6.0)))


def nothing(env, rng):
    pass


def _sensing(times):
    return {k: min(v * times, 0.9) if k in ("dropout", "packet_loss") else v * times for k, v in REALISTIC_SENSING.items()}


# name: (scenario it starts from, changed settings, what happens)
CASES = {
    "fast object": ("follow", {}, fast_object),
    "big object": ("follow", {}, big_object),
    "tiny fast object": ("follow", {}, tiny_fast_object),
    "surrounded by 4": ("follow", {}, surrounded),
    "7 objects in a row": ("follow", {}, stream),
    "object from behind": ("follow", {}, from_behind),
    "object from above": ("follow", {}, from_above),
    "drone fails + object": ("follow", {}, failure_and_object),
    "drone fails in crowd": ("dense", {}, failure_and_object),
    "object in wind gust": ("gust", {}, object_in_gust),
    "object in canyon": ("canyon_run", {}, from_behind),
    "object over hills": ("terrain_follow", {}, stream),
    "fast leader": ("multi_crossing", {"target_speed": 1.2}, nothing),
    "tight formation": ("multi_crossing", {"spacing": 0.9}, nothing),
    "circle formation": ("multi_crossing", {"geometry": "circle"}, nothing),
    "4 drones": ("multi_crossing", {"drones": 4}, nothing),
    "16 drones": ("multi_crossing", {"drones": 16}, nothing),
    "half of sightings lost": ("multi_crossing", {"dropout": 0.5, "noise": 0.06}, nothing),
    "bad GPS": ("multi_crossing", {"gps_bias": 0.25, "gps_noise": 0.08}, nothing),
    "radio almost dead": ("multi_crossing", {"packet_loss": 0.9, "latency": 0.2}, nothing),
    "all sensors 2x worse": ("multi_crossing", _sensing(2), nothing),
    "all sensors bad, crowd": ("dense", _sensing(1), nothing),
}


def start(name, seed):
    """The environment of one stress flight, ready to fly."""
    scenario, changes, setup = CASES[name]
    env = SwarmEnv(replace(Config(), **changes), scenario)
    env.reset(seed=seed)
    setup(env, np.random.default_rng([seed, 77]))
    env.last_observations = env._observe()
    return env


_loaded = {}


def fly(_, name, seed, pilot, shield):
    config = replace(Config(), **CASES[name][1])
    key = (pilot, shield, config)
    if key not in _loaded:
        _loaded[key] = make_controller(config, "baseline" if pilot == "controller" else "learned",
                                       None if pilot == "controller" else pilot, shield)
    controller, env = _loaded[key], start(name, seed)
    if hasattr(controller, "reset"):
        controller.reset()
    observations = env.last_observations
    while env.agents:
        observations, *_ = env.step(controller(observations))
    row = env.summary()
    return {"case": name, "pilot": pilot, "crash": bool(row["failure"]), "rmse": row["slot_rmse_m"],
            "reward": row["mean_return"]}


def stress(pilots, seeds=12, workers=None, shield=False):
    jobs = [(name, SEED_START + k, pilot, shield) for pilot in pilots for name in CASES for k in range(seeds)]
    with Pool(resolve_workers(workers)) as pool:
        return pool.map(fly, jobs)


def table(rows, pilots):
    lines = ["| Situation | " + " | ".join(f"{p}: crashes / error m / reward" for p in pilots) + " |",
             "|---|" + "---|" * len(pilots)]
    for name in [*CASES, "ALL"]:
        cells = []
        for pilot in pilots:
            mine = [r for r in rows if r["pilot"] == pilot and name in (r["case"], "ALL")]
            cells.append(f"{sum(r['crash'] for r in mine)}/{len(mine)} / {np.mean([r['rmse'] for r in mine]):.3f} / "
                         f"{np.mean([r['reward'] for r in mine]):.1f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", nargs="+", help="'controller' or checkpoint files")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--safety-filter", action="store_true")
    args = parser.parse_args()
    print(table(stress(args.pilots, args.seeds, args.workers, args.safety_filter), args.pilots))
