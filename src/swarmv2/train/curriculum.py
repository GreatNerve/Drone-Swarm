"""Stage B curriculum: 4 stages, each warm-started from the previous stage's best.pt, promoted on criteria.

models/v2/curriculum/stageN/ holds each stage's PPO run; status.json records every stage's state.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

from ..io.files import dumps, read_json, write_json_atomic

ROOT = Path("models/v2/curriculum")


@dataclass(frozen=True)
class Stage:
    title: str
    env: dict
    updates: int
    promote_success: float  # rolling training success rate needed for promotion
    promote_val: float      # validation success needed for promotion
    min_updates: int = 50
    lr: float = 3e-4
    drones: tuple = (8,)


# neighbour radio maxima (delay steps at 50 Hz, loss prob, RTK-class GPS sigma m, m/s); drawn per world
COMMS_MILD, COMMS_REAL = (2, 0.1, 0.05, 0.05), (5, 0.25, 0.1, 0.1)
ACTUATOR = (0.05, 0.03, 0.05)  # thrust gain spread, per-step thrust noise, rate noise rad/s

STAGES = {  # env: train.mission options
    1: Stage("Open-space formation, moving target, wind gusts",
             {"family": "rolling", "flat": True, "wind_mps": (0.0, 6.0)},
             1500, 0.95, 0.95, lr=1e-3),  # lr sweep 2026-12-01: 1e-3 > 3e-4 on stage-1 validation
    2: Stage("Rolling terrain, static pillar fields, AGL following",
             {"family": ("rolling", "pillars"), "wind_mps": (0.0, 6.0), "comms": COMMS_MILD, "actuator_noise": ACTUATOR,
              "leader": 0.3},
             2000, 0.92, 0.92, lr=3e-4),
    3: Stage("Narrow canyons, dynamic obstacles, heavy crosswinds",
             {"family": ("canyon", "dynamic", "gates"), "wind_mps": (4.0, 10.0), "crosswind": True, "comms": COMMS_REAL, "actuator_noise": ACTUATOR,
              "popups": 0.5, "leader": 0.5},
             3000, 0.90, 0.92, lr=3e-4),
    4: Stage("Formation morphing DIAMOND/COLUMN/LINE and STEADY/AGILE switches",
             {"family": "mixed", "wind_mps": (0.0, 10.0), "formations": ("DIAMOND", "COLUMN", "LINE"),
              "formation_switch": True, "mode_switch": True, "comms": COMMS_REAL, "actuator_noise": ACTUATOR,
              "popups": 0.5, "leader": 0.5},
             3000, 0.92, 0.95, lr=3e-4),
}


def stage_dir(number, root=ROOT):
    return Path(root) / f"stage{number}"


def read_status(root=ROOT):
    path = Path(root) / "status.json"
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {"stages": {str(n): {"title": s.title, "state": "pending"} for n, s in STAGES.items()}}


def write_status(status, root=ROOT):
    write_json_atomic(Path(root) / "status.json", status)


def promotion_check(stage):
    def check(row):
        if row["update"] < stage.min_updates or row.get("val_success") is None:
            return False
        return (row.get("train_success") or 0.0) >= stage.promote_success and row["val_success"] >= stage.promote_val
    return check


def run(stages=(1, 2, 3, 4), root=ROOT, seed=0, device="auto", init_from=None, smoke=False, updates=None,
        rl_only=False):
    """rl_only: take only the wind estimator from init_from; the policy starts from random weights (pure PPO)."""
    from .train_ppo import SMOKE, PPOConfig, train
    root = Path(root)
    status = read_status(root)
    previous = init_from
    for number in stages:
        stage = STAGES[number]
        entry = status["stages"].setdefault(str(number), {"title": stage.title, "state": "pending"})
        folder = stage_dir(number, root)
        budget = updates or (SMOKE["updates"] if smoke else stage.updates)
        finished = entry.get("state") == "promoted" or (entry.get("state") == "budget_exhausted"
                                                         and entry.get("updates", 0) >= budget)
        if finished and (folder / "best.pt").exists():
            print(f"Stage {number} already {entry['state']}; skipping.", flush=True)
            previous = folder / "best.pt"
            continue
        print(f"\n=== Stage {number}: {stage.title} ===", flush=True)
        cfg = PPOConfig(**{"lr": stage.lr, "drones": stage.drones[0], **(SMOKE if smoke else {}), "updates": budget})
        entry.update({"state": "running", "criteria": {"train_success": stage.promote_success,
                                                       "val_success": stage.promote_val,
                                                       "min_updates": stage.min_updates}})
        write_status(status, root)
        try:
            summary = train(folder, cfg, stage.env, seed, device, previous if previous else None,
                            promote=promotion_check(stage), estimator_only=rl_only and previous == init_from)
        except KeyboardInterrupt:
            entry["state"] = "interrupted"
            write_status(status, root)
            raise
        entry.update({"state": "promoted" if summary["promoted"] else "budget_exhausted",
                      "updates": summary["updates"], "best_score": summary["best_score"],
                      "last": {k: v for k, v in summary["last"].items() if not isinstance(v, dict)}})
        write_status(status, root)
        best = folder / "best.pt"
        previous = best if best.exists() else folder / "latest.pt"
    return status


def main(argv=None):
    p = argparse.ArgumentParser(description="Swarm-V2 4-stage Beta-PPO curriculum")
    p.add_argument("--stages", default="1,2,3,4")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--init-from", help="BPTT checkpoint for the stage-1 warm start")
    p.add_argument("--status", action="store_true", help="print status.json and exit")
    p.add_argument("--updates", type=int, help="per-stage update budget (default: each stage's own)")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--rl-only", action="store_true", help="no BPTT policy warm start (wind estimator only)")
    a = p.parse_args(argv)
    if a.status:
        print(dumps(read_status(a.root), indent=2))
        return 0
    try:
        status = run(tuple(int(s) for s in a.stages.split(",")), a.root, a.seed, a.device, a.init_from, a.smoke,
                     a.updates, a.rl_only)
    except KeyboardInterrupt:
        print("Stopped; run the same command to resume.", flush=True)
        return 130
    print(dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
