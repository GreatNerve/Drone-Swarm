import time

import numpy as np
import pytest
import torch

from swarmflow.files import read_json, read_jsonl
from swarmflow.gradtrain import MAX_REPLAYS, CrashBank, crash_cost, grad_train
from swarmflow.policy import LearnedController
from swarmflow.train import TrainingStopped

TINY = {"scenarios": ["crossing"], "total_steps": 64, "envs": 4, "horizon": 8, "device": "cpu", "width": 32,
        "training_seeds": 2, "eval_every": 10_000, "eval_seeds": 1, "workers": 0}


def test_practice_writes_a_flyable_model_and_the_files_showcase_reads(tmp_path):
    best = grad_train(output=tmp_path / "run", **TINY)
    LearnedController(best)
    assert read_json(tmp_path / "run/finished.json")["environment_steps"] == 64
    assert {"score", "environment_steps", "scenarios"} <= set(read_json(tmp_path / "run/best.json"))
    rows = read_jsonl(tmp_path / "run/evaluations.jsonl")
    assert rows[0]["reason"] == "start" and rows[-1]["environment_steps"] == 64


def test_a_stopped_run_continues_with_its_own_settings(tmp_path):
    with pytest.raises(TrainingStopped):
        grad_train(output=tmp_path / "run", stop_at=time.monotonic(), **TINY)
    assert not (tmp_path / "run/finished.json").exists()
    grad_train(output=tmp_path / "run", **{**TINY, "total_steps": 9999})
    assert read_json(tmp_path / "run/finished.json")["environment_steps"] == 64


def test_crash_cost_grows_as_surfaces_meet_and_is_small_when_clear():
    cost = crash_cost(torch.tensor([[2.0, 2.0, 2.0], [2.0, 0.1, 2.0], [2.0, -0.1, 2.0]]))
    assert cost[0] < 1e-3 < cost[1] < cost[2]


def test_practice_trains_a_model_with_memory_and_keeps_the_average(tmp_path):
    best = grad_train(output=tmp_path / "run", **TINY)
    assert LearnedController(best).model.memory == 32
    saved = torch.load(tmp_path / "run/latest.pt", weights_only=False)
    assert saved["progress"]["mean"].keys() == saved["model"].keys()
    assert not torch.equal(saved["progress"]["mean"]["actor.weight"], saved["model"]["actor.weight"])
    assert {"latest_score", "averaged_score"} <= set(read_jsonl(tmp_path / "run/evaluations.jsonl")[-1])


def test_every_change_can_be_switched_off(tmp_path):
    best = grad_train(output=tmp_path / "run", memory=0, clean_critic=False, average=0.0, replay=0.0, focus=0.0,
                      grad_keep=0.95, blame_limit=10.0, slot_features=False, **TINY)
    assert LearnedController(best).model.memory == 0


def test_practice_only_flights_are_flown_but_never_scored(tmp_path):
    grad_train(output=tmp_path / "run", extra=("steep_crossing", "hill_crossing"), **TINY)
    assert set(read_jsonl(tmp_path / "run/evaluations.jsonl")[-1]["summary"]) == {"crossing"}


def test_a_run_started_by_an_older_version_is_not_continued(tmp_path):
    with pytest.raises(TrainingStopped):
        grad_train(output=tmp_path / "run", stop_at=time.monotonic(), **TINY)
    saved = torch.load(tmp_path / "run/latest.pt", weights_only=False)
    del saved["training"]["memory"]
    torch.save(saved, tmp_path / "run/latest.pt")
    with pytest.raises(ValueError, match="older version"):
        grad_train(output=tmp_path / "run", **TINY)


def test_practice_continues_from_a_model_without_memory(tmp_path):
    plain = grad_train(output=tmp_path / "plain", memory=0, **TINY)
    best = grad_train(output=tmp_path / "run", resume=plain, **TINY)
    assert LearnedController(best).model.memory == 32


def test_crash_bank_drops_solved_and_hopeless_moments():
    bank, rng = CrashBank(size=4), np.random.default_rng(0)
    bank.add({"world": torch.arange(3), "pos": torch.ones(3, 8, 3)})
    assert len(bank) == 3 and set(bank.draw(rng, 9)) == {0, 1, 2}
    assert bank.take([1])["world"].tolist() == [1]
    bank.report(0, crashed=False)
    for _ in range(MAX_REPLAYS):
        bank.report(1, crashed=True)
    assert len(bank) == 1
    bank.add({"world": torch.arange(10, 16), "pos": torch.zeros(6, 8, 3)})
    assert len(bank) == 4


def test_close_practice_continues_from_an_older_model_and_keeps_its_settings(tmp_path):
    from swarmflow.gradtrain import CLOSE
    old = grad_train(output=tmp_path / "old", **TINY)
    best = grad_train(output=tmp_path / "run", resume=old, lr=4e-4, **CLOSE, **TINY)
    assert LearnedController(best).model.quiet == CLOSE["quiet"]
    assert read_json(tmp_path / "run/config.json")["care"] == CLOSE["care"]


def test_quiet_mutes_small_corrections_and_keeps_large_ones():
    from swarmflow.policy import ActorCritic
    model = ActorCritic(quiet=0.12)
    torch.nn.init.zeros_(model.actor.weight)
    for size, kept in ((0.01, 0.15), (1.0, 0.95)):
        torch.nn.init.constant_(model.actor.bias, size)
        share = model.act_from_hidden(torch.zeros(1, 64)).mean().item() / size
        assert share < kept if size < 0.1 else share > kept
