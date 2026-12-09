import pytest

from swarmflow.evaluate import OVERLAP_SCENARIOS, overlap_check, rl_improvement_check


def _row(reason, score, bc):
    return {"reason": reason, "score": score, "bc_coef": bc}


@pytest.mark.parametrize("rows,passed", [
    ([_row("start", 0.9, 1.0), _row("periodic", 0.95, 0.0)], True),
    ([_row("start", 0.9, 1.0), _row("periodic", 0.95, 0.4), _row("periodic", 0.6, 0.0)], False),
    ([_row("start", 0.9, 1.0), _row("periodic", 0.95, 0.4)], False),
    ([], False),
])
def test_rl_improvement_counts_only_training_without_imitation(rows, passed):
    assert rl_improvement_check(rows)["passed"] is passed


def test_overlap_check_needs_every_overlapping_episode_to_survive():
    episodes = [{"scenario": name, "failure": None} for name in OVERLAP_SCENARIOS]
    assert overlap_check({"episodes": episodes})["passed"]
    assert overlap_check({"episodes": [*episodes, {"scenario": "hold", "failure": "collision"}]})["passed"]
    assert not overlap_check({"episodes": [*episodes, {"scenario": "multi_crossing", "failure": "collision"}]})["passed"]
    assert not overlap_check({"episodes": []})["passed"]
