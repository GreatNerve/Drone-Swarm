import json

import numpy as np
import pytest
import torch

from swarmflow import Config
from swarmflow import parallel
from swarmflow.baseline import PredictiveController
from swarmflow.evaluate import evaluate
from swarmflow.parallel import Pool, TrainingEnvs, pick_device, resolve_workers
from swarmflow.policy import OBSERVATION_KEYS, ActorCritic
from swarmflow.train import _collect

CONFIG = Config(drones=4, duration=0.5)


@pytest.fixture(scope="module")
def pool():
    with Pool(2) as workers:
        yield workers


def _devices(monkeypatch, cuda=False, mps=False, problem=None):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(parallel, "_mps_available", lambda: mps)
    monkeypatch.setattr(parallel, "_mps_problem", lambda: problem)


def test_auto_device_prefers_cuda_then_working_mps_then_cpu(monkeypatch, capsys):
    _devices(monkeypatch, cuda=True, mps=True)
    assert pick_device("auto") == "cuda"
    _devices(monkeypatch, mps=True)
    assert pick_device("auto") == "mps"
    _devices(monkeypatch, mps=True, problem="TypeError: float64")
    assert pick_device("auto") == "cpu" and "self-check" in capsys.readouterr().out
    _devices(monkeypatch)
    assert pick_device("auto") == "cpu" and pick_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        pick_device("cuda")


def test_auto_workers_leave_a_core_and_never_exceed_the_limit(monkeypatch):
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    assert resolve_workers(None) == 7 and resolve_workers("auto", limit=4) == 4 and resolve_workers(0) == 0
    with pytest.raises(ValueError):
        resolve_workers(-1)


def _specs(base):
    return [(CONFIG, ["hold", "crossing", "drone_failure"], [base, e], True, 1.5) for e in range(3)]


def _roll(envs, steps=15):
    actions = np.random.default_rng(1).uniform(-1, 1, (steps, 3, CONFIG.drones, 3)).astype(np.float32)
    rows = []
    for t in range(steps):
        results = envs.step(actions[t])
        rows.append([(r["reward"].tolist(), r["done"], r["summary"]) for r in results])
    return json.dumps(rows, default=float), envs.observations


def test_environment_streams_do_not_depend_on_the_worker_split(pool):
    local, local_obs = _roll(TrainingEnvs(Pool(), _specs(5)))
    again, _ = _roll(TrainingEnvs(Pool(), _specs(5)))
    split, split_obs = _roll(TrainingEnvs(pool, _specs(5)))
    assert local == again == split
    for a, b in zip(local_obs, split_obs):
        for agent in a:
            for key in OBSERVATION_KEYS:
                np.testing.assert_array_equal(a[agent][key], b[agent][key])
    assert _roll(TrainingEnvs(Pool(), _specs(6)))[0] != local


@pytest.mark.parametrize("noise", [0.3, None])
def test_cloning_lanes_give_the_same_data_for_any_worker_count(pool, noise):
    teacher = PredictiveController(CONFIG, 0.7, 0.3)
    model = ActorCritic(width=32)
    collected = []
    for workers in (Pool(), pool):
        data, labels = {key: [] for key in OBSERVATION_KEYS}, []
        counts = _collect(model, teacher, CONFIG, ["hold", "crossing"], 25, np.random.default_rng(3), "cpu", data,
                          labels, noise, 1.5, workers, lanes=3)
        collected.append((counts, np.concatenate(labels), {k: np.concatenate(v) for k, v in data.items()}))
    (counts_a, labels_a, data_a), (counts_b, labels_b, data_b) = collected
    assert counts_a == counts_b and len(labels_a) == 25 * CONFIG.drones
    np.testing.assert_array_equal(labels_a, labels_b)
    for key in OBSERVATION_KEYS:
        np.testing.assert_array_equal(data_a[key], data_b[key])


def test_parallel_evaluation_matches_serial():
    arguments = (CONFIG, ["hold", "crossing"], range(1000, 1002), "baseline", None, None)
    serial = evaluate(*arguments, quiet=True, workers=0)
    spread = evaluate(*arguments, quiet=True, workers=2)
    assert json.dumps(serial["episodes"], sort_keys=True) == json.dumps(spread["episodes"], sort_keys=True)
    assert serial["summary"] == spread["summary"]


def test_a_failing_job_raises_and_the_workers_stop():
    with Pool(2) as workers:
        with pytest.raises(RuntimeError, match="worker process failed"):
            workers.map(parallel.episode, [(CONFIG, "hold", 0)])  # no controller was set
        processes = list(workers.processes)
    assert not any(process.is_alive() for process in processes)


def test_loading_a_policy_in_process_leaves_the_torch_random_state_alone():
    model = ActorCritic(width=32)
    before = torch.get_rng_state()
    parallel.set_controller({}, ("model", parallel.model_spec(model)))
    assert torch.equal(before, torch.get_rng_state())
