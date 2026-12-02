import json
import math

import numpy as np
import pytest

from swarmv2 import seeds
from swarmv2.eval.__main__ import main as eval_main
from swarmv2.eval.report import build_report, write_report
from swarmv2.geometry import primitives, raycast_primitives
from swarmv2.smoke import run as run_smoke
from swarmv2.types import DroneState, ModeDirective, ViewerFrame
from swarmv2.viewer.demo import DemoScene, verify_decision
from swarmv2.viewer.scene import validate_frame


def test_locked_contracts_validate_and_round_trip():
    drone = DroneState(position=(1, 2, 3), quaternion=(1, 0, 0, 0))
    directive = ModeDirective("canyon ahead", "STEADY", 0.25, "COLUMN", 1.6, 2.5, 3.0,
                              waypoint_offset_world=(12, 0, 3), verifier_status="OK")
    frame = ViewerFrame(time_s=1.0, drones=(drone,), slots=((1, 2, 3),), target_position=(4, 5, 6),
                        target_velocity=(1, 0, 0), decision=directive.as_dict())
    assert frame.as_dict()["schema"] == 2 and frame.as_dict()["drones"][0]["p"] == [1.0, 2.0, 3.0]
    assert ModeDirective.from_mapping(directive.as_dict()) == directive
    with pytest.raises(ValueError, match="unit length"):
        DroneState(position=(0, 0, 0), quaternion=(2, 0, 0, 0))
    with pytest.raises(ValueError, match="flight_mode"):
        ModeDirective("bad", "WARP", 0.2, "LINE", 1.6, 2.0, 3.0)
    with pytest.raises(ValueError, match="agility_alpha"):
        ModeDirective("bad", "STEADY", 1.1, "LINE", 1.6, 2.0, 3.0)


def test_raycast_primitives_match_analytic_intersections():
    prims = primitives([
        {"kind": "sphere", "p": [5.0, 0.0, 0.0], "radius": 1.0},
        {"kind": "pillar", "x": 5.0, "y": 3.0, "base": -1.0, "height": 2.0, "radius": 0.5},
        {"kind": "box", "x": 5.0, "y": -3.0, "base": -1.0, "sx": 2.0, "sy": 2.0, "sz": 2.0, "yaw": 0.0},
    ])
    origins = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, -3.0, 0.0]])
    directions = np.tile([1.0, 0.0, 0.0], (3, 1))
    distance, _, indices = raycast_primitives(prims, origins, directions, max_distance=20.0)
    np.testing.assert_allclose(distance, [4.0, 4.5, 4.0], atol=1e-9)
    assert indices.tolist() == [0, 1, 2]


def test_phase0_viewer_payload_has_all_visual_layers():
    scene = DemoScene(seed=1000)
    terrain = scene.terrain()
    frame = validate_frame(scene.frame(30.0))
    assert frame["schema"] == 2 and len(frame["drones"]) == 8
    assert len(frame["wind"]) == 49 and len(frame["raycasts"]) == 32
    assert {item["kind"] for item in terrain["obstacles"]} >= {"pillar", "gate"}
    assert {"canyon", "pillar forest", "entry gate"} <= {region["name"] for region in terrain["regions"]}
    assert frame["decision"]["decision"]["verifier_status"] in ("OK", "CLAMPED", "FALLBACK")
    assert all(math.isfinite(value) for drone in frame["drones"] for value in drone["p"] + drone["q"])


def test_verifier_reports_ok_clamped_and_fallback_states():
    valid = {"thought": "hold", "flight_mode": "STEADY", "formation_preset": "LINE", "agility_alpha": 0.2,
             "formation_scale_m": 1.0, "cruise_speed_cap_mps": 2.0, "target_agl_m": 3.0,
             "waypoint_offset_world": [0, 0, 0], "replan_trigger_sec": 1.5}
    assert verify_decision(valid, 0.18)[0]["verifier_status"] == "OK"
    assert verify_decision({**valid, "agility_alpha": 8}, 0.18)[0]["verifier_status"] == "CLAMPED"
    assert verify_decision("not json", 0.18)[0]["verifier_status"] == "FALLBACK"
    assert verify_decision({**valid, "waypoint_offset_world": [float("nan"), 0, 0]}, 0.18)[0][
        "verifier_status"] == "FALLBACK"


def test_eval_compare_cli_writes_json_and_markdown_with_intervals(tmp_path, capsys):
    episodes = [{"scenario": "canyon", "seed": 1000 + index, "drones": 8, "duration_s": 20.0,
                 "failure": None, "collision": False, "min_clearance_m": 0.3, "slot_rmse_m": 0.2 + 0.01 * index,
                 "events": [], "tilt_std_deg": 1.5, "steady_drift_m": 0.04, "wind_est_mae_mps": 0.2,
                 "shield_interventions": 2, "reasoning_switches": 3} for index in range(2)]
    write_report(build_report(episodes, "baseline"), tmp_path / "a.json")
    better = [{**row, "slot_rmse_m": row["slot_rmse_m"] / 2, "steady_drift_m": 0.02} for row in episodes]
    write_report(build_report(better, "candidate"), tmp_path / "b.json")
    eval_main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"),
               "--output", str(tmp_path / "diff.json")])
    diff = json.loads((tmp_path / "diff.json").read_text())
    markdown = (tmp_path / "diff.md").read_text()
    assert diff["summary"]["canyon"]["delta_slot_rmse_m"] == pytest.approx(-0.1025)
    assert diff["intervals"]["canyon"]["success"][0]["low"] is not None
    paired = diff["paired_deltas"]["canyon"]["slot_rmse_m"]
    assert paired["n"] == 2
    assert (paired["low"], paired["high"]) == pytest.approx((-0.105, -0.1))
    assert "success" not in diff["paired_deltas"]["canyon"]
    assert "steady_drift_m" in markdown and "Baseline" in markdown and "[" in markdown
    assert "wrote" in capsys.readouterr().out


def test_browser_free_smoke_gate_passes(capsys):
    assert run_smoke(seed=1000)
    out = capsys.readouterr().out
    assert "SMOKE PASS" in out and "frame generation:" in out


def test_seed_contract_used_by_phase0_demo_is_validation_or_test():
    assert seeds.split_of(1000) == "validation"
    assert seeds.split_of(100000) == "test"
