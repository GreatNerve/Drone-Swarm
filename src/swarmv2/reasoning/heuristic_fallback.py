"""Deterministic offline Layer 3 planner used without an external language model."""
import json


def decide(digest):
    corridor = float(digest.get("corridor_width_m", 20.0))
    wind = float(digest.get("wind_peak_mps", 0.0))
    rmse = float(digest.get("slot_rmse_m", 0.0))
    if corridor < 4.0:
        thought = "Narrow corridor: collapse to column, cap speed, and prioritize stability."
        formation, alpha, speed, mode = "COLUMN", 0.15, 2.2, "STEADY"
    elif wind > 7.0:
        thought = "Strong gust field: keep a compact diamond and reduce agility."
        formation, alpha, speed, mode = "DIAMOND", 0.3, 2.8, "STEADY"
    elif rmse > 1.2:
        thought = "Formation error is growing: tighten spacing and recover slots before increasing speed."
        formation, alpha, speed, mode = "V_SHAPE", 0.4, 3.0, "STEADY"
    else:
        thought = "Open terrain and bounded wind: use a wider diamond at agile cruise."
        formation, alpha, speed, mode = "DIAMOND", 0.72, 5.0, "AGILE"
    return {"thought": thought, "flight_mode": mode, "agility_alpha": alpha,
            "formation_preset": formation, "formation_scale_m": 1.6,
            "cruise_speed_cap_mps": speed, "target_agl_m": float(digest.get("target_agl_m", 3.0)),
            "waypoint_offset_world": [0.0, 0.0, 0.0], "replan_trigger_sec": 1.5}


def as_json(digest):
    return json.dumps(decide(digest))
