import time

import pytest
import torch

from swarmflow.files import read_json, read_jsonl
from swarmflow.gradtrain import crash_cost, grad_train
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
