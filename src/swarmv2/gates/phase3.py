"""Phase 3 gate on held-out seeds 100000+: 8-drone collision-free completion > 95%, slot recovery < 3.5 s after an
obstacle, zero-shot 16 drones > 90%. The stricter v1 verdict (zero failures, recovery within 5 s) is reported too.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .. import seeds as seedlib
from ..device import resolve
from ..io.files import dumps, write_json_atomic

DEFAULT_CHECKPOINT = Path("models/v2/curriculum/stage4/best.pt")
DEFAULT_OUT = Path("models/v2/gates/phase3.json")
SCENARIOS = {
    "rolling_wind": {"terrain": "rolling", "moving_target": True, "wind_mps": (6.0, 6.0), "gusts": True},
    "pillars_wind": {"terrain": "pillars", "moving_target": True, "wind_mps": (4.0, 8.0), "gusts": True},
    "canyon_crosswind": {"terrain": "canyon", "moving_target": True, "wind_mps": (8.0, 8.0), "crosswind": True},
    "dynamic_obstacles": {"terrain": "dynamic", "moving_target": True, "wind_mps": (2.0, 6.0)},
}


def _summary(results):
    success = [s for r in results for s in r["success"]]
    rec = [t for r in results for world in r["recovery_s"] for t in world]
    finite = [t for t in rec if math.isfinite(t)]
    return {"episodes": len(success), "success_rate": float(np.mean(success)) if success else 0.0,
            "failures": int(len(success) - sum(success)), "recovery_events": len(rec),
            "recovery_mean_s": float(np.mean(rec)) if rec else None,
            "recovery_max_s": float(max(rec)) if rec else None,
            "unrecovered": len(rec) - len(finite)}


def run(checkpoint=DEFAULT_CHECKPOINT, n_seeds=20, steps=1500, device="cpu", smoke=False):
    from ..train.train_ppo import evaluate, load_policy
    device = resolve(device)
    seeds = [seedlib.check(seedlib.TEST_START + i, "test") for i in range(n_seeds)]
    model, estimator, _ = load_policy(checkpoint, device)
    report = {"checkpoint": str(checkpoint), "seeds": [seeds[0], seeds[-1]], "steps": steps, "smoke": smoke,
              "per_scenario": {}}
    for drones in (8, 16):
        results = []
        for name, env in SCENARIOS.items():
            r = evaluate(model, drones, seeds, env, steps, device, estimator)
            report["per_scenario"][f"{name}_{drones}"] = _summary([r])
            results.append(r)
        report[f"drones_{drones}"] = _summary(results)
    s8, s16 = report["drones_8"], report["drones_16"]
    rec = s8["recovery_mean_s"]
    report["checks"] = [
        {"name": "8 drones collision-free completion > 95%", "value": s8["success_rate"],
         "passed": s8["success_rate"] > 0.95},
        {"name": "slot recovery after obstacle < 3.5 s (mean, unrecovered count as inf)", "value": rec,
         "passed": rec is not None and rec < 3.5},
        {"name": "zero-shot 16 drones success > 90%", "value": s16["success_rate"],
         "passed": s16["success_rate"] > 0.90},
    ]
    report["passed"] = all(c["passed"] for c in report["checks"])
    report["strict_v1_passed"] = (s8["failures"] == 0 and s16["failures"] == 0
                                  and (s8["recovery_max_s"] is None or s8["recovery_max_s"] <= 5.0))
    return report


def _smoke_checkpoint(path, device):
    """Untrained policy so the gate plumbing runs before any training (smoke only)."""
    from ..train.train_ppo import PPOConfig, SMOKE, train
    return train(Path(path).parent, PPOConfig(**SMOKE), {}, 0, device)["out"]


def main(argv=None):
    p = argparse.ArgumentParser(description="Swarm-V2 Phase 3 exit gate")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    checkpoint = Path(a.checkpoint)
    if a.smoke:
        a.seeds, a.steps = 1, 8
        if not checkpoint.exists():
            checkpoint = Path("models/v2/smoke/phase3_ppo/latest.pt")
            _smoke_checkpoint(checkpoint, resolve(a.device))
    torch.set_grad_enabled(False)
    report = run(checkpoint, a.seeds, a.steps, a.device, a.smoke)
    write_json_atomic(a.out, report)
    print(dumps({k: report[k] for k in ("checks", "passed", "strict_v1_passed")}, indent=2))
    return 0 if report["passed"] or a.smoke else 1


if __name__ == "__main__":
    raise SystemExit(main())
