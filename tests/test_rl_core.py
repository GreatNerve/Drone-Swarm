import json
import signal
import sys

import numpy as np
import pytest

from swarmflow import Config, SwarmEnv
from swarmflow import cli, curriculum
from swarmflow import train as training
from swarmflow.env import (CLOSING_SPEED_CAP_M_S, FAILURE_PENALTY, NEIGHBOR_MARGIN_M, OBSTACLE_WEIGHT, TRACKING_WEIGHT,
                           REWARD_ERROR_CAP_M, closing_risk)
from swarmflow.files import read_jsonl
from swarmflow.scenarios import Obstacle

CONFIG = Config(drones=4, duration=.2)
TINY = {"horizon": 8, "epochs": 1, "envs": 1, "eval_seeds": 1, "width": 32, "critic_warmup": 0}


def _bc(folder):
    return [row["bc_coef"] for row in read_jsonl(folder / "training.jsonl") if row["type"] == "ppo"]


def _expected(updates, fade, steps=8):
    total = updates * steps
    return [training.imitation_weight(steps * (k + 1) / total, 1.0, 0.0, fade) for k in range(updates)]


def test_imitation_weight_reaches_zero_at_the_fade_point_and_stays_there():
    weights = [training.imitation_weight(f, 1.0, 0.0, 0.6) for f in (0.0, 0.3, 0.6, 0.61, 0.9, 1.0)]
    assert weights == pytest.approx([1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    assert training.imitation_weight(0.5, 1.0, 0.5, 1.0) == pytest.approx(0.75)  # the old full-stage schedule
    assert curriculum.COMMON["bc_coef_end"] == 0.0 and 0 < curriculum.COMMON["bc_fade"] < 1


def test_training_logs_the_fade_and_records_it(tmp_path):
    training.train(CONFIG, ["hold"], total_steps=40, output=tmp_path, clone_steps=4, clone_epochs=1, bc_fade=0.6,
                   **TINY)
    assert _bc(tmp_path) == pytest.approx(_expected(5, 0.6))
    assert _bc(tmp_path)[2:] == [0.0, 0.0, 0.0]
    assert json.loads((tmp_path / "config.json").read_text())["bc_fade"] == 0.6
    final = [row for row in read_jsonl(tmp_path / "evaluations.jsonl") if row["reason"] == "final"]
    assert final[0]["bc_coef"] == 0.0


def test_continuing_mid_fade_follows_the_same_schedule(tmp_path, monkeypatch):
    real_step, steps = training.Worker.step, []

    def step(self, actions):
        steps.append(1)
        if len(steps) == 3:
            signal.raise_signal(signal.SIGINT)
        return real_step(self, actions)

    monkeypatch.setattr(training.Worker, "step", step)
    with pytest.raises(KeyboardInterrupt):
        training.train(CONFIG, ["hold"], total_steps=40, output=tmp_path, clone_steps=4, clone_epochs=1,
                       bc_fade=0.6, **TINY)
    assert len(_bc(tmp_path)) == 1
    monkeypatch.setattr(training.Worker, "step", real_step)
    training.train(CONFIG, ["hold"], total_steps=1, output=tmp_path, continue_run=True, bc_fade=0.9)
    assert _bc(tmp_path) == pytest.approx(_expected(5, 0.6))


def _object_toward(env, drone, direction, gap, speed):
    """An object that ends the next step `gap` m from `drone`, moving along -direction at `speed` m/s."""
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    radius = 0.3
    end = env.positions[drone] + direction * (gap + radius + env.config.radius)
    velocity = -direction * speed
    start = env.time
    return Obstacle("probe", end - velocity * env.config.dt, velocity, radius, start)


def test_reward_stays_bounded_under_extreme_closing_speeds():
    risk = closing_risk(np.array([-1.0, 0.0, 0.5, 50.0]), np.array([1e9, 1e9, -1e9, 1e9]), 1.0, 0.5)
    assert np.all((risk >= 0) & (risk <= 1))
    env = SwarmEnv(Config(drones=4), "hold")
    env.reset(seed=3)
    env.positions = env.slots() + np.array([30., 0, 0])
    env.velocities[:] = 0
    directions = [(1, 1, 2), (-1, 1, 2), (1, -1, 2), (-1, -1, 2), (0, 0, 1), (0, 0, -1)]  # clear of the neighbours
    env.obstacle_list = [_object_toward(env, 0, d, 0.05, 500.0) for d in directions]
    _, reward, terminated, *_ = env.step({a: np.ones(3) / np.sqrt(3) for a in env.agents})
    assert not any(terminated.values())
    dt = env.config.dt
    capped = REWARD_ERROR_CAP_M
    worst_cost = ((2 * capped - 1) + TRACKING_WEIGHT + 0.12 * 9 + 6 * NEIGHBOR_MARGIN_M ** 2 + OBSTACLE_WEIGHT * 2
                  + 0.005 * 9 + 0.001 * 400)
    assert all(np.isfinite(r) and r >= dt * (1 - worst_cost) - 1e-9 for r in reward.values())
    assert min(reward.values()) / (1 - 0.99) > -FAILURE_PENALTY


def test_closing_object_costs_more_than_a_receding_one_at_the_same_gap():
    rewards = {}
    for sign in (1, -1):
        env = SwarmEnv(Config(drones=2), "hold")
        env.reset(seed=3)
        env.velocities[:] = 0
        env.obstacle_list = [_object_toward(env, 0, (0, 0, 1), 1.5, 2.0 * sign)]
        _, reward, *_ = env.step({a: np.zeros(3) for a in env.agents})
        rewards[sign] = reward["drone_0"]
    assert rewards[1] < rewards[-1] - 0.005  # 1.5 m is outside the static 1 m zone, inside the 2 m closing zone
    assert closing_risk(1.5, -2.0, 1.0, 0.5) == closing_risk(1.5, 0.0, 1.0, 0.5) == 0.0
    assert closing_risk(1.5, 2 * CLOSING_SPEED_CAP_M_S, 1.0, 0.5) == closing_risk(1.5, CLOSING_SPEED_CAP_M_S, 1.0, 0.5)


def test_closing_neighbours_cost_more_than_separating_ones():
    rewards = {}
    for sign in (1, -1):
        env = SwarmEnv(Config(drones=2), "hold")
        env.reset(seed=3)
        middle = env.positions.mean(axis=0)
        start = 0.5 + 0.05 * sign  # both cases end the step at the same positions, 0.64 m apart (surface)
        env.positions[0], env.positions[1] = middle - [start, 0, 0], middle + [start, 0, 0]
        env.velocities[:] = 0
        env.velocities[0, 0], env.velocities[1, 0] = 1.0 * sign, -1.0 * sign
        _, reward, terminated, *_ = env.step({a: env.velocities[i] / 3 for i, a in enumerate(env.agents)})
        assert not any(terminated.values())
        rewards[sign] = reward["drone_0"]
    assert rewards[1] < rewards[-1] - 0.003  # 0.64 m is outside the static 0.45 m zone


def test_no_teacher_stages_train_pure_ppo_in_their_own_folder(tmp_path):
    models = tmp_path / "models"
    args = curriculum.stage_arguments(2, 0, models, teacher=False)
    assert (args["clone_steps"], args["dagger_rounds"], args["bc_coef"]) == (0, 0, 0.0)
    assert args["output"] == str(models / "stage2-seed0")
    assert args["resume"] == str(models / "stage1-seed0" / "best.pt")
    assert curriculum.stage_arguments(2, 0, models)["clone_steps"] > 0
    assert curriculum.NO_TEACHER_DIR == curriculum.MODELS_DIR / "noteacher"


def test_no_teacher_pipeline_option_uses_the_separate_folder(monkeypatch):
    calls = []
    monkeypatch.setattr(curriculum, "run_pipeline", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(sys, "argv", ["swarmflow", "pipeline", "--no-teacher", "--allow-sleep"])
    cli.main()
    (positional, keywords), = calls
    assert positional[2] == str(curriculum.NO_TEACHER_DIR) and keywords["teacher"] is False
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["swarmflow", "pipeline", "--allow-sleep"])
    cli.main()
    assert calls[0][0][2] == str(curriculum.MODELS_DIR) and calls[0][1]["teacher"] is True


def test_no_teacher_runs_stay_out_of_the_main_status_and_showcase(tmp_path):
    models = tmp_path / "models"
    run = curriculum.stage_dir(1, 0, models / "noteacher")
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}")
    (run / "best.json").write_text("{}")
    assert curriculum.trained_runs(models) == [] and curriculum.training_status(models) is None
    assert curriculum.trained_runs(models / "noteacher") == [run]


def test_a_new_stage_without_cloning_starts_with_fresh_exploration(tmp_path):
    first = training.train(CONFIG, ["hold"], total_steps=8, output=tmp_path / "a", init_log_std=-3.0, **TINY)
    training.train(CONFIG, ["hold", "crossing"], total_steps=8, output=tmp_path / "b",
                   resume=first.with_name("best.pt"), bc_coef=0.0, **TINY)
    ppo = [row for row in read_jsonl(tmp_path / "b" / "training.jsonl") if row["type"] == "ppo"]
    assert ppo[0]["action_std"] > 0.19 and ppo[0]["bc_coef"] == 0.0


def test_parallel_environments_fly_different_phases():
    from swarmflow.train import Worker
    config = Config(drones=2, duration=2.0)
    workers = [Worker(config, ["hold"], np.random.default_rng([0, i]), False) for i in range(8)]
    cuts = 0
    for _ in range(40):
        for worker in workers:
            result = worker.step([np.zeros(3)] * 2)
            if result["done"] and result["summary"] is None:
                cuts += 1
                assert result["ended"].all() and not result["terminated"].any()
    assert cuts >= 6
    assert len({worker.env.steps for worker in workers}) > 4
