"""Situations beyond the flights and faults that training has met so far."""
import numpy as np
import pytest
import torch

from swarmflow import gradtrain
from swarmflow.baseline import PredictiveController
from swarmflow.config import Config
from swarmflow.curriculum import SHOWCASE_SCENARIOS
from swarmflow.files import load_torch, read_jsonl
from swarmflow.gpusim import GpuSwarm, limit_blame
from swarmflow.gradtrain import CrashBank, grad_train
from swarmflow.policy import ActorCritic, ModelController
from swarmflow.stress import CASES, start

TINY = {"scenarios": ["crossing"], "total_steps": 96, "envs": 4, "horizon": 8, "device": "cpu", "width": 32,
        "training_seeds": 2, "eval_every": 10_000, "eval_seeds": 1, "workers": 0}


def _controller(memory=32):
    torch.manual_seed(0)
    model = ActorCritic(separate_critic=True, width=32, gap_features=True, threat_features=True, residual=True,
                        memory=memory).eval()
    torch.nn.init.normal_(model.remember.weight, std=0.3)
    return ModelController(model)


def _finite(tensors):
    return all(torch.isfinite(t).all() for t in tensors if t is not None)


# Sensors -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["self", "neighbors", "obstacles"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_broken_sensor_reading_never_breaks_a_command(key, bad):
    controller, env = _controller(), start("surrounded by 4", 1)
    for k in range(8):
        observations = {a: {n: v.copy() for n, v in o.items()} for a, o in env.last_observations.items()}
        if k == 3:
            observations["drone_0"][key].reshape(-1)[1] = bad
        actions = controller(observations)
        assert all(np.isfinite(a).all() and np.abs(a).max() <= 1 for a in actions.values())
        env.step(actions)
    assert torch.isfinite(controller.state).all()


def test_a_broken_object_row_is_the_same_as_a_lost_one():
    env = start("surrounded by 4", 1)
    while not any(o["obstacles"][0, 7] for o in env.last_observations.values()):
        env.step(PredictiveController(env.config)(env.last_observations))
    broken, lost = ({a: {n: v.copy() for n, v in o.items()} for a, o in env.last_observations.items()} for _ in range(2))
    for agent in broken:
        broken[agent]["obstacles"][0, 2], lost[agent]["obstacles"][0] = np.nan, 0.0
    a, b = _controller()(broken), _controller()(lost)
    for agent in a:
        np.testing.assert_allclose(a[agent], b[agent], atol=1e-6)


@pytest.mark.parametrize("value", [0.0, 1e-9, 1e3, 1e6])
def test_extreme_readings_keep_commands_finite(value):
    env = start("surrounded by 4", 1)
    observations = {a: {n: np.full_like(v, value) for n, v in o.items()} for a, o in env.last_observations.items()}
    assert all(np.isfinite(a).all() for a in _controller()(observations).values())


# Simulator ---------------------------------------------------------------------------------------------------------

def test_gradients_stay_finite_when_everything_touches():
    sim = GpuSwarm(Config(), ["dense", "multi_crossing"], 4, [0, 1], sensing=1.5)
    sim.s["pos"] = torch.zeros_like(sim.s["pos"]) + torch.tensor([4.0, 0.9, 3.0])  # all drones at one point
    actions = torch.zeros(32, 3, requires_grad=True)
    out = sim.step(actions)
    (out["reward"].sum() - out["gaps"].sum() + sim.observe()["obstacles"].sum()).backward()
    assert _finite([actions.grad, out["reward"], out["gaps"]])


def test_gradients_stay_finite_with_an_object_inside_a_drone_and_no_motion():
    sim = GpuSwarm(Config(), ["dense"], 2, [0])
    sim.s["pos"] = sim.w["obs_origin"][:, :1].expand(-1, 8, -1).clone()
    sim.s["vel"] = torch.zeros_like(sim.s["vel"])
    actions = torch.zeros(16, 3, requires_grad=True)
    out = sim.step(actions)
    (out["reward"].sum() - out["gaps"].sum()).backward()
    assert _finite([actions.grad])


def test_limited_blame_is_finite_and_bounded_over_a_crowded_flight():
    torch.manual_seed(0)
    model = ActorCritic(separate_critic=True, width=32, gap_features=True, threat_features=True, residual=True, memory=8)
    torch.nn.init.normal_(model.actor.weight, std=2.0)  # a wild policy
    sim = GpuSwarm(Config(), ["dense", "slalom"], 4, [0, 1], sensing=1.5)
    observation, state, total = sim.observe(), None, 0.0
    for k in range(40):
        raw, state = model.act_step(observation, state)
        out = sim.step(raw.tanh())
        total = total + out["reward"].sum() - 100 * out["gaps"].clamp(max=0.0).sum()
        state = sim.limit_blame(1.0, state)
        observation = sim.observe()
    total.backward()
    assert _finite([p.grad for p in model.actor_parameters()])


def test_one_flight_never_changes_the_gradient_of_another():
    a, b = torch.ones(2, 3, requires_grad=True), torch.ones(2, 3, requires_grad=True)
    for tensor, wild in ((a, 1.0), (b, 1e8)):
        (limit_blame(5.0, 2, tensor)[0] * torch.tensor([[1.0], [wild]])).sum().backward()
    assert torch.equal(a.grad[0], b.grad[0])


def test_every_flight_type_flies_finite_to_its_end_with_wild_commands():
    sim = GpuSwarm(Config(), SHOWCASE_SCENARIOS, 36, [0, 1], sensing=3.0)
    sim.reset(torch.ones(36, dtype=torch.bool), worlds=np.arange(36))
    torch.manual_seed(0)
    with torch.no_grad():
        for k in range(480):
            out = sim.step(torch.rand(288, 3) * 2 - 1)
            if k % 60 == 0:
                assert _finite([*sim.observe().values(), *sim.observe(clean=True).values(), out["reward"], out["gaps"]])
    assert _finite(sim.s.values())


# Training ----------------------------------------------------------------------------------------------------------

def test_a_broken_flight_is_restarted_and_never_reaches_the_weights(tmp_path, monkeypatch):
    broken, real = [], GpuSwarm.step

    def step(self, actions):
        out = real(self, actions)
        if len(broken) < 3:
            broken.append(1)
            self.s["pos"] = self.s["pos"].clone()
            self.s["pos"][0] = float("nan")
        return out

    monkeypatch.setattr(GpuSwarm, "step", step)
    grad_train(output=tmp_path / "run", **TINY)
    saved = load_torch(tmp_path / "run/latest.pt")
    for part in (saved["model"], saved["progress"]["slow"], saved["progress"]["mean"]):
        assert all(torch.isfinite(v).all() for v in part.values())


def test_a_breakdown_goes_back_to_the_best_model_with_smaller_steps(tmp_path, monkeypatch):
    scores, real = iter([0.9, 0.9, 0.95, 0.3, 0.3] + [0.9] * 20), gradtrain.validate

    def validate(*args):
        row = real(*args)
        row["score"] = row["plain_score"] = next(scores)
        return row

    monkeypatch.setattr(gradtrain, "validate", validate)
    settings = {**TINY, "total_steps": 96, "eval_every": 32}
    grad_train(output=tmp_path / "run", **settings)
    rows = read_jsonl(tmp_path / "run/evaluations.jsonl")
    assert [r["returned_to_best"] for r in rows[:3]] == [False, False, True]
    best, saved = load_torch(tmp_path / "run/best.pt"), load_torch(tmp_path / "run/latest.pt")
    assert best["environment_steps"] == 32
    assert saved["progress"]["step_scale"] == 0.5


def test_crash_bank_survives_empty_full_and_oversized_batches():
    bank, rng = CrashBank(4), np.random.default_rng(0)
    assert len(bank.draw(rng, 5)) == 0
    bank.add({"world": torch.arange(0)})
    bank.add({"world": torch.arange(9)})  # more than fits
    assert len(bank) == 4
    bank.add({"world": torch.arange(2)})  # full: replaces instead of growing
    assert len(bank) == 4 and len(bank.draw(rng, 99)) == 4


# Hard flights ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_every_stress_flight_is_repeatable_and_flyable(name):
    first, again = start(name, 900_000), start(name, 900_000)
    assert [(o.origin.tolist(), o.start) for o in first.obstacle_list] == [(o.origin.tolist(), o.start)
                                                                            for o in again.obstacle_list]
    controller = PredictiveController(first.config)
    for _ in range(60):
        if first.agents:
            first.step(controller(first.last_observations))
    assert np.isfinite(first.positions).all() and first.steps > 0


@pytest.mark.parametrize("name", CASES)
def test_a_model_trained_for_eight_drones_accepts_every_stress_flight(name):
    env = start(name, 900_001)
    actions = _controller()(env.last_observations)
    assert len(actions) == env.config.drones and all(np.isfinite(a).all() for a in actions.values())


def test_slot_inputs_say_whether_the_way_back_is_free():
    from swarmflow.policy import SetEncoder
    relative, velocity = torch.tensor([[3.0, 0.0, 0.0]]), torch.tensor([[-1.5, 0.0, 0.0]])  # arrives in 2 s
    miss, when, gap = SetEncoder._pass(relative, velocity, torch.tensor([0.5]))
    assert miss.norm() < 1e-5 and abs(float(when) - 2.0) < 1e-5 and abs(float(gap) - (-0.68)) < 1e-5
    encoder = SetEncoder(32, True, True, slot_features=True)
    rows = torch.zeros(2, 1, 8)
    rows[:, 0, :7], rows[:, 0, 7] = torch.tensor([3.0, 0, 0, -1.5, 0, 0, 0.5]), 1.0
    own = torch.zeros(2, 17)
    own[1, 1] = 2.0  # only this drone's slot is 2 m beside it, off the object's path
    out = encoder(rows, own)
    assert torch.isfinite(out).all() and not torch.allclose(out[0], out[1])


@pytest.mark.parametrize("own", [torch.zeros(1, 17), torch.full((1, 17), 1e6), -torch.full((1, 17), 1e6)])
def test_slot_inputs_stay_finite_at_extremes(own):
    from swarmflow.policy import SetEncoder
    encoder = SetEncoder(32, True, True, slot_features=True)
    for relative in (0.0, 1e-9, 1e6):
        rows = torch.zeros(1, 2, 8)
        rows[..., 0], rows[..., 7] = relative, 1.0
        rows.requires_grad_()
        out = encoder(rows, own.clone())
        out.sum().backward()
        assert torch.isfinite(out).all() and torch.isfinite(rows.grad).all()


@pytest.mark.parametrize("scenario", ["steep_crossing", "hill_crossing"])
def test_practice_objects_reach_the_formation(scenario):
    from swarmflow.env import SwarmEnv
    steepest = 0.0
    for seed in range(20):
        env = SwarmEnv(Config(), scenario)
        env.reset(seed=seed)
        assert env.obstacle_list
        for obj in env.obstacle_list:
            env.time = (obj.start + obj.end) / 2
            centre = env.target()[0] - [env.config.stand_off, 0, 0]
            assert np.linalg.norm(obj.position(env.time) - centre) < 2.5
            fall = obj.velocity - env.target(obj.start)[1]
            steepest = min(steepest, fall[2] / np.linalg.norm(fall))
    assert steepest < (-0.8 if scenario == "steep_crossing" else -0.2)


def test_a_higher_score_wins_unless_a_flight_almost_touched():
    from swarmflow.evaluate import checkpoint_score
    row = {"success_rate": 1.0, "mean_slot_rmse_m": 0.2, "events": 1, "recovered_events": 1, "min_surface_clearance_m": 0.09}
    assert checkpoint_score({"crossing": row}, 0.05) > checkpoint_score({"crossing": row})
    assert checkpoint_score({"crossing": {**row, "min_surface_clearance_m": 0.01}}, 0.05) < checkpoint_score({"crossing": row}, 0.05)
