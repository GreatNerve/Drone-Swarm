"""Compact world digest for low-frequency reasoning."""
import json

import numpy as np


def build_digest(terrain, state, wind_estimate, slots, target_velocity, clearance=None, history=(),
                 time_in_formation_s=0.0, lookahead_m=20.0):
    positions = state.position.reshape(-1, 3)
    speeds = np.linalg.norm(state.velocity.reshape(-1, 3), axis=-1)
    slot_rmse = float(np.sqrt(np.mean((state.position - slots) ** 2)))
    clearance = np.asarray(clearance).reshape(-1) if clearance is not None else np.full(len(positions), 10.0)
    digest = {
        "corridor_width_m": round(float(min(lookahead_m, 2 * np.maximum(clearance.min(), 0.1))), 2),
        "max_slope": round(float(np.max(np.linalg.norm(terrain.gradient(positions[:, 0], positions[:, 1]),
                                                     axis=-1))), 3),
        "obstacle_density": round(float(len(terrain.collision_primitives()) / max(terrain.size_m, 1.0)), 3),
        "wind_mean_mps": [round(float(value), 2) for value in np.mean(wind_estimate.reshape(-1, 3), axis=0)],
        "wind_peak_mps": round(float(np.max(np.linalg.norm(wind_estimate.reshape(-1, 3), axis=-1))), 2),
        "swarm_spread_m": round(float(np.max(np.linalg.norm(positions - positions.mean(axis=0), axis=-1))), 2),
        "slot_rmse_m": round(slot_rmse, 3),
        "mean_speed_mps": round(float(speeds.mean()), 2),
        "target_velocity_mps": [round(float(value), 2) for value in target_velocity.reshape(-1)[:3]],
        "time_in_current_formation_sec": round(float(time_in_formation_s), 2),
        "memory": list(history)[-3:],
    }
    return digest


def digest_tokens(digest):
    return max(1, len(json.dumps(digest, separators=(",", ":"))) // 4)
