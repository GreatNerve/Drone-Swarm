"""Canonical Phase 5 scenarios and deterministic closed-loop rollouts."""
from dataclasses import dataclass
import math

import numpy as np

from ..controllers.geometric_baseline import GeometricBaseline
from ..eval.metrics import tilt_deg
from ..reasoning.digest import build_digest
from ..reasoning.heuristic_fallback import decide as heuristic_decide
from ..reasoning.verifier import verify
from ..safety.vo_shield import ShieldConfig, VelocityObstacleShield
from ..sim.aerodynamics import WindField
from ..train.swarm_env import SwarmEnv, SwarmEnvConfig


@dataclass(frozen=True)
class Scenario:
    name: str
    terrain: str
    duration_s: float
    wind_mps: float
    formation: str
    dynamic: bool = False


SCENARIOS = {
    "steady_gust_hold": Scenario("steady_gust_hold", "rolling", 18.0, 6.0, "DIAMOND"),
    "agile_target_track": Scenario("agile_target_track", "rolling", 20.0, 4.0, "V_SHAPE"),
    "rolling_hills": Scenario("rolling_hills", "rolling", 24.0, 5.0, "COLUMN"),
    "narrow_canyon": Scenario("narrow_canyon", "canyon", 25.0, 7.0, "COLUMN"),
    "dynamic_crossing": Scenario("dynamic_crossing", "dynamic", 25.0, 8.0, "LINE", True),
    "mixed_full_mission": Scenario("mixed_full_mission", "gates", 32.0, 8.0, "DIAMOND", True),
}


@dataclass(frozen=True)
class Variant:
    name: str
    wind_estimator: bool
    shield: bool
    reasoning: bool
    agility_alpha: float = 0.5


VARIANTS = {
    "V1": Variant("V1", False, False, False, 0.0),
    "V2": Variant("V2", False, True, True),
    "V3": Variant("V3", True, False, True),
    "V4": Variant("V4", True, True, False),
    "V5a": Variant("V5a", True, True, True),
    "V5b": Variant("V5b", True, True, True),
}


def scenario(name):
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose one of {tuple(SCENARIOS)}")
    return SCENARIOS[name]


def run_episodes(scenario_name, variant_name, seeds, layer3_backend=None):
    """Run one variant across seeds in parallel worlds and return per-seed metrics."""
    spec, variant = scenario(scenario_name), VARIANTS[variant_name]
    seeds = np.asarray(seeds, dtype=np.int64)
    env_config = SwarmEnvConfig(worlds=len(seeds), drones=8, terrain_kind=spec.terrain,
                                seed=int(seeds[0]), duration_s=spec.duration_s,
                                wind_mean_mps=(spec.wind_mps * 0.7, spec.wind_mps * 0.2, 0.0),
                                wind_gust_sigma_mps=spec.wind_mps * 0.25, ray_sensors=False,
                                clearance_normals=variant.shield)
    env = SwarmEnv(env_config)
    env.mode = type(env.mode)("Scenario mission.", "AGILE" if variant.agility_alpha > 0.5 else "STEADY",
                              variant.agility_alpha, spec.formation, 1.6, 3.0, 3.0, verifier_status="OK")
    controller = GeometricBaseline()
    shield = VelocityObstacleShield(ShieldConfig(enabled=variant.shield))
    observation = env.reset()
    clean = np.zeros((len(seeds), 8), dtype=float)
    track_sq = np.zeros(len(seeds), dtype=float)
    steps = np.zeros(len(seeds), dtype=int)
    failure = np.zeros(len(seeds), dtype=bool)
    min_clearance = np.full(len(seeds), np.inf)
    tilt_samples = []
    wind_errors = []
    reasoning_switches = 0
    last_decision = env.mode
    next_reasoning = 0.0
    while env.step_count * env.config.dt < spec.duration_s:
        time_s = env.step_count * env.config.dt
        active = ~failure
        actual_wind = env.wind.at(env.state.position)
        control_wind = actual_wind if variant.wind_estimator else None
        slots = observation["slots"]
        action = controller.act(env.state, slots, wind=control_wind,
                                agility_alpha=env.mode.agility_alpha)
        action, changed = shield.apply(action, env.state, clearance=observation["clearance"],
                                       clearance_normal=observation.get("clearance_normal"))
        observation, reward, done, info = env.step_actions(action)
        track_sq[active] += np.mean(np.sum((env.state.position - slots) ** 2, axis=-1)[active], axis=-1)
        steps[active] += 1
        min_clearance[active] = np.minimum(min_clearance[active], np.min(observation["clearance"][active], axis=-1))
        failure |= np.asarray(info["failure"]).any(axis=-1) & active
        tilt_samples.append(tilt_deg(env.state.quaternion).reshape(len(seeds), -1).mean(axis=-1))
        estimate = actual_wind if variant.wind_estimator else np.zeros_like(actual_wind)
        wind_errors.append(np.mean(np.linalg.norm(estimate - actual_wind, axis=-1).reshape(len(seeds), -1), axis=-1))
        if variant.reasoning and time_s >= next_reasoning:
            digest = build_digest(env.terrain, env.state, actual_wind, slots, env._target_velocity(time_s)[:, None, :],
                                  observation["clearance"].reshape(-1), time_in_formation_s=time_s)
            payload = (layer3_backend or heuristic_decide)(digest)
            gate = verify(payload, radius_m=env.vehicle.radius_m, corridor_width_m=digest["corridor_width_m"],
                          current=env.mode, time_in_mode_s=time_s, emergency=digest["corridor_width_m"] < 2.2)
            reasoning_switches += int(gate.directive.formation_preset != last_decision.formation_preset or
                                      gate.directive.flight_mode != last_decision.flight_mode)
            last_decision = gate.directive
            env.mode = gate.directive
            next_reasoning = time_s + 1.5
    rows = []
    for index, seed in enumerate(seeds):
        count = max(int(steps[index]), 1)
        rows.append({"scenario": scenario_name, "variant": variant_name, "seed": int(seed), "drones": 8,
                     "duration_s": float(count * env.config.dt), "failure": "collision" if failure[index] else None,
                     "collision": bool(failure[index]), "min_clearance_m": float(min_clearance[index]),
                     "slot_rmse_m": float(math.sqrt(track_sq[index] / count)),
                     "events": [], "tilt_std_deg": float(np.std([row[index] for row in tilt_samples], ddof=1)),
                     "steady_drift_m": float(math.sqrt(track_sq[index] / count)),
                     "wind_est_mae_mps": float(np.mean([row[index] for row in wind_errors])),
                     "shield_interventions": int(shield.interventions / len(seeds)),
                     "reasoning_switches": reasoning_switches, "reasoning_transitions": reasoning_switches})
    return rows
