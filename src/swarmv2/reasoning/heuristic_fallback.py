"""Deterministic rule planner: a pure function of the digest (offline tests, ablations, LLM fallback)."""
from swarmv2.config import DemoConfig

NARROW_M, OPEN_M, WINDY_MPS, STEEP_DEG = 6.0, 14.0, 6.0, 12.0


def plan(digest):
    terrain, wind, swarm, target = digest["terrain"], digest["wind"], digest["swarm"], digest["target"]
    memory = digest.get("memory") or []
    previous_mode = memory[-1]["flight_mode"] if memory else "STEADY"
    width = min(terrain["width_ahead_m"][:2] or [OPEN_M * 2])
    slope = abs(terrain["slope_ahead_deg"])
    windy = wind["speed_mps"] > WINDY_MPS
    narrow = width < NARROW_M or terrain["obstacle_density"] > 0.45
    open_cut = OPEN_M * (0.85 if previous_mode == "AGILE" else 1.0)  # hysteresis
    agl = round(min(max(DemoConfig.target_agl_m + 0.45 * slope + (1.0 if windy else 0.0), 2.0), 8.0), 2)
    dx, dy = target["rel"][0], target["rel"][1]
    norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    reach = min(norm, 12.0)
    offset = [round(dx / norm * reach, 2), round(dy / norm * reach, 2), 0.0]
    if narrow:
        out = ("STEADY", 0.1, "COLUMN", 1.0, 1.2, 1.0, f"corridor {width:.1f} m: column, slow")
    elif windy or slope > STEEP_DEG:
        out = ("STEADY", 0.2, "LINE", 1.8, 2.0, 1.5,
               f"wind {wind['speed_mps']:.1f} m/s, slope {slope:.0f} deg: steady line")
    elif width >= open_cut and swarm["slot_rmse_m"] < 0.6:
        out = ("AGILE", 0.8, "V_SHAPE", 1.6, 4.5, 1.5, f"open {width:.1f} m: agile cruise")
    else:
        out = ("STEADY", 0.35, "DIAMOND", 1.6, 2.5, 1.5, "moderate terrain: steady diamond")
    mode, alpha, formation, scale, cruise, replan, thought = out
    return {"thought": thought, "flight_mode": mode, "agility_alpha": alpha, "formation_preset": formation,
            "formation_scale_m": scale, "cruise_speed_cap_mps": cruise, "target_agl_m": agl,
            "waypoint_offset_world": offset, "replan_trigger_sec": replan}
