"""Cross-phase data contracts.

Simulation tensors use (worlds, drones, ...) and vectorized physics steps. A control
tick is 0.02 s with five 0.004 s substeps. Positions and velocities use a right-handed,
z-up world frame. Hamilton quaternions [w, x, y, z] rotate body axes (x forward, y left,
z up) into world axes. Angular velocity is body-frame rad/s.

The standalone viewer frame describes one world. Physics owns the rigid-body state,
with no pose overrides. Collision avoidance is an explicit, switchable control-layer
operation. See seeds.py for the scenario seed contract and PROGRESS.md for the phase gates.
"""
from dataclasses import dataclass
import math

import numpy as np

from .config import FLIGHT_MODES, FORMATIONS

VERIFIER_STATUSES = ("OK", "CLAMPED", "FALLBACK")
VIEWER_SCHEMA_VERSION = 2
DIRECTIVE_BOUNDS = {
    "agility_alpha": (0.0, 1.0),
    "cruise_speed_cap_mps": (0.5, 10.0),
    "target_agl_m": (1.2, 15.0),
    "replan_trigger_sec": (0.5, 5.0),
}


def _finite_tuple(value, length, name):
    values = tuple(float(item) for item in value)
    if len(values) != length or not all(math.isfinite(item) for item in values):
        raise ValueError(f"{name} must contain {length} finite numbers")
    return values


def _rounded(values, digits):
    return np.round(np.asarray(values, dtype=float), digits).tolist()


@dataclass(frozen=True)
class DroneState:
    """One drone in the canonical world frame (metres, seconds, radians/second)."""

    position: tuple
    velocity: tuple = (0.0, 0.0, 0.0)
    quaternion: tuple = (1.0, 0.0, 0.0, 0.0)
    angular_velocity: tuple = (0.0, 0.0, 0.0)
    thrust_n: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "position", _finite_tuple(self.position, 3, "position"))
        object.__setattr__(self, "velocity", _finite_tuple(self.velocity, 3, "velocity"))
        quaternion = _finite_tuple(self.quaternion, 4, "quaternion")
        if abs(math.sqrt(sum(item * item for item in quaternion)) - 1.0) > 1e-5:
            raise ValueError("quaternion must be unit length and ordered [w, x, y, z]")
        object.__setattr__(self, "quaternion", quaternion)
        object.__setattr__(self, "angular_velocity",
                           _finite_tuple(self.angular_velocity, 3, "angular_velocity"))
        object.__setattr__(self, "thrust_n", float(self.thrust_n))
        if not math.isfinite(self.thrust_n) or self.thrust_n < 0.0:
            raise ValueError("thrust_n must be finite and nonnegative")

    def viewer_dict(self):
        return {"p": _rounded(self.position, 4), "q": _rounded(self.quaternion, 6)}


@dataclass(frozen=True)
class ModeDirective:
    """Verified Layer 3 command. The thought field carries a short decision rationale."""

    thought: str
    flight_mode: str
    agility_alpha: float
    formation_preset: str
    formation_scale_m: float
    cruise_speed_cap_mps: float
    target_agl_m: float
    waypoint_offset_world: tuple = (0.0, 0.0, 0.0)
    replan_trigger_sec: float = 1.5
    verifier_status: str = "OK"

    def __post_init__(self):
        if self.flight_mode not in FLIGHT_MODES:
            raise ValueError(f"flight_mode must be one of {FLIGHT_MODES}")
        if self.formation_preset not in FORMATIONS:
            raise ValueError(f"formation_preset must be one of {FORMATIONS}")
        if self.verifier_status not in VERIFIER_STATUSES:
            raise ValueError(f"verifier_status must be one of {VERIFIER_STATUSES}")
        for name in ("agility_alpha", "formation_scale_m", "cruise_speed_cap_mps", "target_agl_m",
                     "replan_trigger_sec"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in DIRECTIVE_BOUNDS:
                low, high = DIRECTIVE_BOUNDS[name]
                if not low <= value <= high:
                    raise ValueError(f"{name} must be in [{low}, {high}]")
            elif value <= 0.0:
                raise ValueError("formation_scale_m must be positive")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "thought", str(self.thought)[:500])
        object.__setattr__(self, "waypoint_offset_world",
                           _finite_tuple(self.waypoint_offset_world, 3, "waypoint_offset_world"))

    @classmethod
    def from_mapping(cls, value):
        return cls(**{key: value[key] for key in cls.__dataclass_fields__ if key in value})

    def as_dict(self):
        return {"thought": self.thought, "flight_mode": self.flight_mode,
                "agility_alpha": self.agility_alpha, "formation_preset": self.formation_preset,
                "formation_scale_m": self.formation_scale_m,
                "cruise_speed_cap_mps": self.cruise_speed_cap_mps,
                "target_agl_m": self.target_agl_m,
                "waypoint_offset_world": list(self.waypoint_offset_world),
                "replan_trigger_sec": self.replan_trigger_sec,
                "verifier_status": self.verifier_status}


@dataclass(frozen=True)
class ViewerFrame:
    """Versioned payload exchanged by the viewer API."""

    time_s: float
    drones: tuple
    slots: tuple
    target_position: tuple
    target_velocity: tuple
    wind: tuple = ()
    obstacles: tuple = ()
    decision: dict | None = None
    metrics: dict | None = None
    raycasts: tuple = ()

    def __post_init__(self):
        time_s = float(self.time_s)
        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and nonnegative")
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "drones", tuple(self.drones))
        if not all(isinstance(drone, DroneState) for drone in self.drones):
            raise ValueError("drones must contain DroneState values")
        slots = tuple(_finite_tuple(slot, 3, "slot") for slot in self.slots)
        if len(slots) != len(self.drones):
            raise ValueError("one slot per drone")
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "target_position", _finite_tuple(self.target_position, 3, "target_position"))
        object.__setattr__(self, "target_velocity", _finite_tuple(self.target_velocity, 3, "target_velocity"))
        object.__setattr__(self, "wind", tuple(
            (_finite_tuple(p, 3, "wind position"), _finite_tuple(v, 3, "wind velocity")) for p, v in self.wind
        ))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        object.__setattr__(self, "raycasts", tuple(self.raycasts))
        object.__setattr__(self, "metrics", dict(self.metrics or {}))

    def as_dict(self):
        return {"schema": VIEWER_SCHEMA_VERSION, "time": round(self.time_s, 3),
                "drones": [drone.viewer_dict() for drone in self.drones],
                "slots": _rounded(self.slots, 4),
                "target": {"p": _rounded(self.target_position, 4),
                           "v": _rounded(self.target_velocity, 4)},
                "wind": [{"p": _rounded(p, 2), "v": _rounded(v, 3)} for p, v in self.wind],
                "obstacles": list(self.obstacles), "decision": self.decision,
                "metrics": self.metrics, "raycasts": list(self.raycasts)}
