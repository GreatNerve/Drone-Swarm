from swarmv2.eval.benchmark_suite import run_matrix
from swarmv2.eval.scenarios import SCENARIOS, VARIANTS, run_episodes


def test_scenario_rollout_contract():
    rows = run_episodes("narrow_canyon", "V5a", [100000, 100001])
    assert len(rows) == 2
    for row in rows:
        assert row["variant"] == "V5a" and row["scenario"] == "narrow_canyon"
        assert row["seed"] >= 100000 and row["drones"] == 8
        assert "reasoning_switches" in row and "shield_interventions" in row


def test_matrix_reports_all_variant_scenario_cells():
    report = run_matrix([100000, 100001], scenarios=["narrow_canyon"], variants=["V1", "V5a"])
    assert report["matrix"]["V1"]["narrow_canyon"] == 2
    assert report["matrix"]["V5a"]["narrow_canyon"] == 2
    assert len(report["episodes"]) == 4
    assert report["metadata"]["seed_start"] == 100000
    assert report["metadata"]["seed_manifest_sha256"]
