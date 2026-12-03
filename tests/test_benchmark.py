import json
import sys

import numpy as np
import pytest
import torch
from torch import nn

from swarmflow import Config, SwarmEnv
from swarmflow import benchmark
from swarmflow.curriculum import stage_dir
from swarmflow.policy import ActorOnly
from swarmflow.train import train


def test_interval_across_training_seeds_uses_student_t():
    stat = benchmark.mean_ci([0.9, 1.0, 0.95])
    half = 4.303 * np.std([0.9, 1.0, 0.95], ddof=1) / np.sqrt(3)
    assert stat["n"] == 3 and stat["mean"] == pytest.approx(0.95)
    assert stat["low"] == pytest.approx(0.95 - half) and stat["high"] == pytest.approx(0.95 + half)
    assert benchmark.mean_ci([0.7]) == {"mean": 0.7, "low": None, "high": None, "n": 1}
    assert benchmark.mean_ci([None])["mean"] is None


def test_finished_units_are_reused_and_changed_ones_flown(tmp_path):
    config = Config(drones=4, duration=.2)
    item = benchmark.unit("baseline", None, config, "hold", range(0, 2))
    with benchmark.Evaluator(tmp_path, workers=0) as evaluator:
        first = evaluator.run([item])
    assert (evaluator.fresh, evaluator.reused) == (1, 0) and len(first[0]) == 2
    with benchmark.Evaluator(tmp_path, workers=0) as evaluator:
        again = evaluator.run([item, benchmark.unit("baseline", None, config, "hold", range(0, 3))])
    assert (evaluator.fresh, evaluator.reused) == (1, 1)
    assert again[0] == first[0] and len(again[1]) == 3


def test_every_swarm_size_builds_a_valid_environment():
    base = Config()
    for drones in benchmark.SWARM_SIZES:
        config = benchmark.size_config(base, drones)
        assert (config.drones, config.spacing, config.neighbors) == (drones, base.spacing, base.neighbors)
        env = SwarmEnv(config, "crossing")
        observations, _ = env.reset(seed=0)
        assert len(observations) == drones
        assert observations["drone_0"]["neighbors"].shape == (base.neighbors, 8)
        env.step({agent: np.zeros(3) for agent in env.agents})
        assert not env.failure
    assert benchmark.sensing_config(base, 2.0).packet_loss == pytest.approx(0.2)
    assert benchmark.sensing_config(benchmark.sensing_config(base, 2.0), 0.0).gps_noise == 0.0


@pytest.mark.parametrize("width,gap,threat,memory,slot", [
    (32, False, False, 0, False), (64, True, False, 0, False), (128, True, True, 0, False), (128, True, True, 32, False),
    (128, True, True, 32, True)])
def test_size_estimates_match_the_network(width, gap, threat, memory, slot):
    model = ActorOnly(width, gap, threat, memory=memory, slot_features=slot)
    assert benchmark.actor_parameters(width, gap, threat, memory, slot) == sum(p.numel() for p in model.parameters())
    linear = []
    hooks = [m.register_forward_hook(lambda m, i, o: linear.append(o[..., :1].numel() * m.in_features * m.out_features))
             for m in model.modules() if type(m) is nn.Linear]
    rows = torch.zeros(1, 6, 8)
    rows[..., 0], rows[..., 7] = 2.0, 1.0
    model.act({"self": torch.zeros(1, 17), "neighbors": rows, "obstacles": rows.clone()})
    for hook in hooks:
        hook.remove()
    queries = 4 if threat else 1
    attention = 2 * (queries * width * width + 2 * 6 * width * width + 2 * queries * 6 * width + queries * width * width)
    recall = 3 * memory * (width + memory)
    assert benchmark.actor_macs(width, gap, threat, 6, 6, memory, slot) == sum(linear) + attention + recall
    estimate = benchmark.esp32_estimate(100_000, 10_000, 1_000_000, "int8", 0.05)
    assert estimate["estimated_ms_per_decision"] == pytest.approx(1000 * 1e6 / (240e6 * 0.5))
    assert estimate["feasible_estimate"] and estimate["weights_and_activations_fit_sram"]
    assert not benchmark.esp32_estimate(400_000, 10_000, 1e6, "fp32", 0.05)["weights_and_activations_fit_sram"]


def test_benchmark_writes_reports_and_resumes(tmp_path, monkeypatch):
    models = tmp_path / "models"
    train(Config(drones=4, duration=.2), ["hold"], total_steps=8, horizon=8, epochs=1, output=stage_dir(1, 0, models),
          envs=1, eval_seeds=1, width=32, clone_steps=4, clone_epochs=1, stage=1)
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # figures are optional
    options = dict(seeds=1, scenarios=("hold",), robust_scenarios=("hold",), levels=(0.0, 1.0), sizes=(2, 4),
                   size_scenarios=("hold",), workers=0)
    report = benchmark.run_benchmark(models, tmp_path / "out", **options)
    out = tmp_path / "out"
    for name in ("benchmark.json", "BENCHMARK.md", "heldout.csv", "training_seeds.csv", "robustness.csv",
                 "swarm_size.csv", "learning_curves.csv", "deployment.csv"):
        assert (out / name).exists(), name
    assert report["figures"] == [] and not (out / "figures").exists()
    assert set(report["heldout"]["controllers"]) == {"learned", "baseline", "learned_with_filter"}
    assert report["seed_stats"]["training_seeds"] == 1 and report["seed_stats_noteacher"] is None
    assert [r["drones"] for r in report["sizes"]["rows"]] == [2, 2, 4, 4]
    assert report["curves"]["runs"][0]["best_in_pure_rl_phase"] is False and report["curves"]["rows"]
    assert {r["variant"] for r in report["deployment"]["variants"]} >= {"fp32", "int8"}
    again = benchmark.run_benchmark(models, out, **options)
    assert again["units"]["fresh"] == 0 and again["units"]["reused"] == report["units"]["fresh"] + \
        report["units"]["reused"]
    assert json.loads((out / "benchmark.json").read_text())["units"]["fresh"] == 0
