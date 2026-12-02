"""Play recorded hover telemetry through the existing viewer frame interface."""
from bisect import bisect_right
import math

from ..io.files import read_json
from .scene import make_frame

REPLAY_FORMAT = "swarmv2.crosswind_hover.v1"


class HoverReplay:
    def __init__(self, path):
        try:
            data = read_json(path)
            if data["format"] != REPLAY_FORMAT:
                raise ValueError("unknown replay format")
            self.seed = data["seed"]
            self.samples = data["samples"]
            self.times = [sample["time_s"] for sample in self.samples]
            if (not self.times or self.times[0] != 0 or not all(map(math.isfinite, self.times))
                    or any(after <= before for before, after in zip(self.times, self.times[1:]))):
                raise ValueError("sample times must start at zero and increase")
            self.target = data["target_position_m"]
            self.heightfield = data["terrain"]
            self.motor_limit = data["max_motor_thrust_n"]
            self.radius = data["drone_radius_m"]
            self.description = data["controller"]
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot load hover replay {path}: {error}") from error

    def terrain(self):
        return {**self.heightfield, "replay": True}

    def trace(self, time_s, limit=None):
        return []

    def frame(self, time_s):
        sample = self.samples[max(0, bisect_right(self.times, time_s) - 1)]
        position = sample["position_m"]
        wind = sample["wind_world_mps"]
        tilt = sample["tilt_deg"]
        clearance = sample["terrain_clearance_m"]
        return make_frame(
            sample["time_s"], [position], [sample["quaternion_wxyz"]], [self.target], self.target,
            (0.0, 0.0, 0.0), [(position, wind)],
            metrics={
                "region": "Crosswind hover",
                "wind_speed_mps": math.hypot(*wind),
                "speed_mps": math.hypot(*sample["velocity_mps"]),
                "agl_m": clearance + self.radius,
                "mean_tilt_deg": tilt,
                "max_tilt_deg": tilt,
                "tracking_error_m": sample["tracking_error_m"],
                "terrain_clearance_m": clearance,
                "ctbr": sample["ctbr"],
                "motor_thrust_n": sample["motor_thrust_n"],
                "max_motor_thrust_n": self.motor_limit,
                "finished": time_s >= self.times[-1],
                "physics": self.description,
            },
        )
