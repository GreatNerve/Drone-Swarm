"""Deterministic verifier: clamp a directive to safe bounds; on any invalid output fall back to STEADY defaults."""
import copy
import json
import math
from dataclasses import dataclass

from swarmv2.config import FLIGHT_MODES, FORMATIONS, DemoConfig, VehicleConfig

_DEMO = DemoConfig()
STEADY_DEFAULT = {
    "thought": "default STEADY hold", "flight_mode": "STEADY", "agility_alpha": 0.0,
    "formation_preset": _DEMO.formation, "formation_scale_m": _DEMO.formation_scale_m,
    "cruise_speed_cap_mps": _DEMO.cruise_speed_mps, "target_agl_m": _DEMO.target_agl_m,
    "waypoint_offset_world": [0.0, 0.0, 0.0], "replan_trigger_sec": _DEMO.reasoning_period_s,
}
_ALPHA_RANGE = {"STEADY": (0.0, 0.5), "AGILE": (0.5, 1.0)}
_NUMBERS = ("agility_alpha", "formation_scale_m", "cruise_speed_cap_mps", "target_agl_m", "replan_trigger_sec")


@dataclass(frozen=True)
class Bounds:
    speed_mps: tuple = (0.5, 6.0)
    agl_m: tuple = (1.0, 12.0)
    scale_m: tuple = (2.5 * VehicleConfig.radius_m, 4.0)  # spacing above 2.5 drone radii
    replan_s: tuple = (0.5, 2.0)
    waypoint_m: float = 30.0
    waypoint_z_m: float = 5.0
    thought_chars: int = 280


def _clamp(x, lo, hi):
    return min(max(x, lo), hi)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} is not a finite number")
    return float(value)


class Verifier:
    def __init__(self, bounds=Bounds()):
        self.bounds = bounds
        self.faults = []  # {"t", "kind", "detail"}
        self.clamped = 0

    def default(self):
        return copy.deepcopy(STEADY_DEFAULT)

    def fault(self, kind, detail, t=None):
        self.faults.append({"t": t, "kind": kind, "detail": str(detail)[:200]})

    def verify(self, raw, t=None):
        """raw: dict, JSON string or None (timeout). Returns (directive, ok); not ok means STEADY defaults."""
        if raw is None:
            self.fault("timeout", "no output", t)
            return self.default(), False
        try:
            data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
            if not isinstance(data, dict):
                raise ValueError("output is not an object")
            return self._clean(data), True
        except (ValueError, TypeError, KeyError) as error:
            self.fault("invalid", f"{type(error).__name__}: {error}", t)
            return self.default(), False

    def _clean(self, data):
        b = self.bounds
        mode, formation = data["flight_mode"], data["formation_preset"]
        if mode not in FLIGHT_MODES or formation not in FORMATIONS:
            raise ValueError(f"unknown flight_mode/formation_preset {mode!r}/{formation!r}")
        offset = data["waypoint_offset_world"]
        if not isinstance(offset, (list, tuple)) or len(offset) != 3:
            raise ValueError("waypoint_offset_world must have 3 entries")
        off = [_number(v, "waypoint_offset_world") for v in offset]
        norm = math.hypot(off[0], off[1])
        if norm > b.waypoint_m:
            off[0], off[1] = off[0] * b.waypoint_m / norm, off[1] * b.waypoint_m / norm
        off[2] = _clamp(off[2], -b.waypoint_z_m, b.waypoint_z_m)
        raw = {k: _number(data[k], k) for k in _NUMBERS}
        out = {
            "thought": str(data.get("thought", ""))[:b.thought_chars],
            "flight_mode": mode,
            "agility_alpha": _clamp(raw["agility_alpha"], *_ALPHA_RANGE[mode]),
            "formation_preset": formation,
            "formation_scale_m": _clamp(raw["formation_scale_m"], *b.scale_m),
            "cruise_speed_cap_mps": _clamp(raw["cruise_speed_cap_mps"], *b.speed_mps),
            "target_agl_m": _clamp(raw["target_agl_m"], *b.agl_m),
            "waypoint_offset_world": off,
            "replan_trigger_sec": _clamp(raw["replan_trigger_sec"], *b.replan_s),
        }
        self.clamped += sum(out[k] != raw[k] for k in _NUMBERS)
        return out
