import json
import math

import numpy as np
import pytest

from swarmv2.reasoning.digest import build_digest, digest_tokens
from swarmv2.reasoning.heuristic_fallback import decide
from swarmv2.reasoning.planner import AsyncPlanner, PlannerConfig
from swarmv2.reasoning.verifier import SAFE_DEFAULTS, verify
from swarmv2.sim.physics import SwarmState
from swarmv2.sim.terrain import make_terrain


def _valid():
    return {"thought": "safe", "flight_mode": "STEADY", "agility_alpha": 0.2, "formation_preset": "LINE",
            "formation_scale_m": 1.2, "cruise_speed_cap_mps": 2.0, "target_agl_m": 3.0,
            "waypoint_offset_world": [0, 0, 0], "replan_trigger_sec": 1.5}


def test_verifier_valid_clamped_fallback_and_narrow_corridor():
    assert verify(_valid()).status == "OK"
    result = verify({**_valid(), "agility_alpha": 9, "cruise_speed_cap_mps": 99})
    assert result.status == "CLAMPED" and result.directive.agility_alpha == 1.0
    narrow = verify(_valid(), corridor_width_m=3.2)
    assert narrow.directive.cruise_speed_cap_mps <= 3.5
    assert verify("not json").directive == SAFE_DEFAULTS


def test_verifier_fuzz_thousand_payloads_never_raises():
    rng = np.random.default_rng(0)
    payloads = ["{}", "[]", "{", None, 3.5, True, {"flight_mode": "STEADY"}]
    replacements = [None, float("nan"), float("inf"), "garbage", {}, [], -1e12, 1e12]
    for _ in range(1000):
        payload = _valid()
        key = rng.choice(list(payload))
        payload[key] = replacements[int(rng.integers(0, len(replacements)))]
        if rng.random() < 0.1:
            payload = json.dumps(payload)[: int(rng.integers(0, 15))]
        payloads.append(payload)
    for payload in payloads:
        result = verify(payload)
        assert result.directive.flight_mode in ("STEADY", "AGILE")
        assert math.isfinite(result.directive.agility_alpha)


def test_digest_heuristic_and_async_planner_are_bounded():
    terrain = make_terrain("canyon", seed=1000)
    state = SwarmState.hover(1, 4, altitude=5.0)
    slots = state.position.copy()
    digest = build_digest(terrain, state, state.position, slots, state.velocity[..., 0, :], clearance=[0.7],
                          time_in_formation_s=4.0)
    assert digest_tokens(digest) < 400
    planner = AsyncPlanner(config=PlannerConfig(period_s=0.0, timeout_s=1.0))
    assert planner.maybe_submit(digest)
    planner.future.result(timeout=2.0)
    directive = planner.poll()
    assert directive.flight_mode in ("STEADY", "AGILE")
    planner.close()
