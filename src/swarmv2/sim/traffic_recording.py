"""Read traffic injection timings exported by the mission viewer."""
import json
from pathlib import Path

from ..config import FORMATIONS
from .mission import CASES, INJECTION_VELOCITIES


def read_recording(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("case") not in CASES:
        raise ValueError(f"{path}: expected a traffic recording with a mission case")
    formation = data.get("formation")
    if formation is not None and formation not in FORMATIONS:
        raise ValueError(f"{path}: invalid formation")
    injections = data.get("injections")
    if not isinstance(injections, list) or not injections:
        raise ValueError(f"{path}: recording must include at least one injection")
    schedule = {}
    for row in injections:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: each injection needs a tick and direction")
        tick, direction = row.get("tick"), row.get("direction")
        if type(tick) is not int or tick < 0 or not isinstance(direction, str) or direction not in INJECTION_VELOCITIES:
            raise ValueError(f"{path}: each injection needs a non-negative integer tick and a valid direction")
        schedule.setdefault(tick, []).append(direction)
    return data["case"], formation, schedule
