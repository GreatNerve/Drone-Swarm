"""Resumable four-stage terrain curriculum definitions."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class StageSpec:
    name: str
    terrain: str
    drones: int
    wind_max_mps: float
    duration_s: float
    survival_gate: float
    slot_rmse_gate_m: float


STAGES = {
    "3.1": StageSpec("3.1", "rolling", 8, 6.0, 30.0, 0.98, 0.30),
    "3.2": StageSpec("3.2", "pillars", 8, 6.0, 30.0, 0.95, 0.35),
    "3.3": StageSpec("3.3", "canyon", 8, 10.0, 35.0, 0.93, 0.35),
    "3.4": StageSpec("3.4", "gates", 8, 10.0, 40.0, 0.95, 0.35),
}

MISSION_CASES = {
    "3.1": ("rolling",),
    "3.2": ("pillars", "gates", "rolling"),
    "3.3": ("head_on", "crossing", "canyon", "rolling", "pillars", "gates"),
    "3.4": ("mixed", "head_on", "crossing", "canyon", "rolling", "pillars", "gates"),
}


def stage_spec(name):
    if name not in STAGES:
        raise ValueError(f"unknown curriculum stage {name!r}; choose one of {tuple(STAGES)}")
    return STAGES[name]


def gate_passed(spec, survival, slot_rmse_m):
    return survival >= spec.survival_gate and slot_rmse_m <= spec.slot_rmse_gate_m


def load_state(path):
    path = Path(path)
    if not path.exists():
        return {"stage": "3.1", "completed": [], "metrics": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def advance(state, stage, survival, slot_rmse_m):
    spec = stage_spec(stage)
    if not gate_passed(spec, survival, slot_rmse_m):
        return state, False
    state = {"stage": spec.name, "completed": list(state.get("completed", [])) + [spec.name],
             "metrics": {**state.get("metrics", {}), spec.name: {"survival": survival,
                                                                 "slot_rmse_m": slot_rmse_m}}}
    state["stage"] = {"3.1": "3.2", "3.2": "3.3", "3.3": "3.4", "3.4": "done"}[spec.name]
    return state, True
