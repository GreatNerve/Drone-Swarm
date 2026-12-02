"""Strict Layer 3 output parser, schema validator and physics-bounds verifier."""
from dataclasses import dataclass
import json
import math

from ..config import FLIGHT_MODES, FORMATIONS
from ..types import ModeDirective

SAFE_DEFAULTS = ModeDirective("Holding safe STEADY defaults.", "STEADY", 0.2, "DIAMOND", 1.6, 1.5, 3.0,
                              (0.0, 0.0, 0.0), 1.5, "FALLBACK")


@dataclass(frozen=True)
class VerificationResult:
    directive: ModeDirective
    clamped: tuple = ()
    fault: str | None = None

    @property
    def status(self):
        return self.directive.verifier_status

    def as_trace(self):
        return {"decision": self.directive.as_dict(), "clamped": list(self.clamped),
                "fault": self.fault}


def _fallback(message):
    return VerificationResult(SAFE_DEFAULTS, (), message)


def _bounded(value, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return low, True
    if not math.isfinite(value):
        return low, True
    bounded = min(max(value, low), high)
    return bounded, bounded != value


def verify(payload, radius_m=0.18, corridor_width_m=None, current=None, time_in_mode_s=0.0,
           minimum_dwell_s=3.0, emergency=False):
    """Validate one planner response; every malformed input returns safe defaults."""
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
            return _fallback(f"invalid JSON: {error}")
    if not isinstance(payload, dict):
        return _fallback("planner output is not a JSON object")
    if payload.get("flight_mode") not in FLIGHT_MODES or payload.get("formation_preset") not in FORMATIONS:
        return _fallback("unknown flight_mode or formation_preset")
    clamped = []
    values = {}
    bounds = {
        "agility_alpha": (0.0, 1.0),
        "formation_scale_m": (max(2.5 * radius_m, 0.5), 4.0),
        "cruise_speed_cap_mps": (0.5, 10.0),
        "target_agl_m": (1.2, 15.0),
        "replan_trigger_sec": (0.5, 5.0),
    }
    for key, (low, high) in bounds.items():
        values[key], did_clamp = _bounded(payload.get(key, getattr(SAFE_DEFAULTS, key)), low, high)
        if did_clamp:
            clamped.append(key)
    if corridor_width_m is not None and corridor_width_m < 4.0 and values["cruise_speed_cap_mps"] > 3.5:
        values["cruise_speed_cap_mps"] = 3.5
        clamped.append("cruise_speed_cap_mps")
    offset = payload.get("waypoint_offset_world", (0.0, 0.0, 0.0))
    try:
        offset = tuple(float(item) for item in offset)[:3]
    except (TypeError, ValueError):
        offset = (0.0, 0.0, 0.0)
        clamped.append("waypoint_offset_world")
    if len(offset) != 3:
        offset = tuple(offset) + (0.0,) * (3 - len(offset))
    bounded_offset = tuple(min(max(item, -50.0), 50.0) for item in offset)
    if bounded_offset != offset:
        clamped.append("waypoint_offset_world")
    if current is not None and not emergency and time_in_mode_s < minimum_dwell_s:
        if payload.get("formation_preset") != current.formation_preset:
            values["formation_preset"] = current.formation_preset
            clamped.append("formation_preset")
        if payload.get("flight_mode") != current.flight_mode:
            values["flight_mode"] = current.flight_mode
            clamped.append("flight_mode")
    status = "CLAMPED" if clamped else "OK"
    try:
        directive = ModeDirective(
            thought=str(payload.get("thought", ""))[:500],
            flight_mode=values.get("flight_mode", payload["flight_mode"]),
            agility_alpha=values["agility_alpha"],
            formation_preset=values.get("formation_preset", payload["formation_preset"]),
            formation_scale_m=values["formation_scale_m"],
            cruise_speed_cap_mps=values["cruise_speed_cap_mps"],
            target_agl_m=values["target_agl_m"],
            waypoint_offset_world=bounded_offset,
            replan_trigger_sec=values["replan_trigger_sec"],
            verifier_status=status)
    except (TypeError, ValueError) as error:
        return _fallback(f"contract validation failed: {error}")
    return VerificationResult(directive, tuple(dict.fromkeys(clamped)))
