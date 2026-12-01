import json
import time

import numpy as np
import pytest
import torch

from swarmv2.config import VehicleConfig
from swarmv2.gates.phase4 import main
from swarmv2.reasoning.heuristic_fallback import plan
from swarmv2.reasoning.llm_backend import LLMBackend, ReplayMiss
from swarmv2.reasoning.planner import AsyncPlanner
from swarmv2.reasoning.verifier import STEADY_DEFAULT, Verifier
from swarmv2.safety import ShieldConfig, VOShield
from swarmv2.sim.physics import hover_state
from swarmv2.sim.terrain import Terrain

DIGEST = {"swarm": {"slot_rmse_m": 0.1}, "target": {"rel": [10.0, 0.0, 0.0]}, "wind": {"speed_mps": 1.0},
          "terrain": {"width_ahead_m": [20.0, 20.0, 20.0], "slope_ahead_deg": 0.0, "obstacle_density": 0.0}}


def test_verifier_clamps_and_falls_back():
    v = Verifier()
    out, ok = v.verify({**plan(DIGEST), "cruise_speed_cap_mps": 99.0, "formation_scale_m": 0.01})
    assert ok and out["cruise_speed_cap_mps"] == 6.0 and out["formation_scale_m"] >= 2.5 * VehicleConfig.radius_m
    for bad in ("{oops", {"flight_mode": "FAST"}, None):
        out, ok = v.verify(bad)
        assert not ok and out == STEADY_DEFAULT
    assert len(v.faults) == 3


def test_async_planner_never_blocks_and_keeps_memory():
    def slow(digest):
        time.sleep(0.3)
        return plan(digest)

    planner = AsyncPlanner(backend=slow)
    start = time.perf_counter()
    for k in range(50):
        planner.update(k * 0.02, dict(DIGEST))
    assert time.perf_counter() - start < 0.2 and planner.stats["requests"] == 1
    time.sleep(0.5)
    planner.update(1.0, dict(DIGEST))
    assert planner.directive["flight_mode"] == "AGILE" and len(planner.memory) <= 3


def test_llm_backend_replays_without_network(tmp_path):
    cache = tmp_path / "c.jsonl"
    reply = {"choices": [{"message": {"content": json.dumps(plan(DIGEST))}}]}
    backend = LLMBackend(cache_path=cache, transport=lambda url, body, key: reply, env_path=tmp_path / ".env")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=x\n")
    text = backend(DIGEST)
    replay = LLMBackend(cache_path=cache, replay_only=True)
    assert replay(DIGEST) == text
    with pytest.raises(ReplayMiss):
        replay({**DIGEST, "t": 1})


def test_shield_hands_over_before_wall_and_toggles():
    wall = [[2.0, 0.0, 1.5, 0.2, 5.0, 3.0, 0.0]]
    terrain = Terrain.from_lists(40.0, boxes=[wall], n_worlds=1)
    state = hover_state(1, 2, p=torch.tensor([[[0.0, 0.0, 1.5], [0.0, 3.0, 1.5]]]))
    state.v[..., 0] = 4.0
    hover = torch.tensor([0.9 * 9.81, 0.0, 0.0, 0.0]).expand(1, 2, 4)
    shield = VOShield(cfg=ShieldConfig(horizon_s=0.4))
    out = shield(state, hover, terrain)
    assert shield.stats()["triggers"] >= 1 and not torch.equal(out, hover)
    assert shield.set_enabled(False) is None and torch.equal(shield(state, hover, terrain), hover)
    hocbf = VOShield(cfg=ShieldConfig(mode="hocbf"))
    assert torch.isfinite(hocbf(state, hover, terrain)).all()


def test_gate_smoke():
    assert main(["--smoke", "--only", "stalls"]) == 0


def test_shield_uses_radio_view_of_neighbours():
    terrain = Terrain.from_lists(40.0, n_worlds=1)
    state = hover_state(1, 2, p=torch.tensor([[[0.0, 0.0, 3.0], [1.6, 0.0, 3.0]]]))
    state.v[0, 0, 0], state.v[0, 1, 0] = 2.0, -2.0
    hover = torch.tensor([0.9 * 9.81, 0.0, 0.0, 0.0]).expand(1, 2, 4)
    truth = (state.p[:, None].expand(1, 2, 2, 3), state.v[:, None].expand(1, 2, 2, 3))
    for mode in ("backup", "hocbf"):
        shield = VOShield(cfg=ShieldConfig(mode=mode, horizon_s=0.4))
        assert not torch.equal(shield(state, hover, terrain, others=truth), hover)
    stale = (truth[0] + torch.tensor([0.0, 20.0, 0.0]) * (1 - torch.eye(2))[None, :, :, None], torch.zeros_like(truth[1]))
    shield = VOShield(cfg=ShieldConfig(horizon_s=0.4))
    assert torch.equal(shield(state, hover, terrain, others=stale), hover)
