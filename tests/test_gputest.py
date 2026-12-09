import pytest
import torch

from swarmflow.config import Config
from swarmflow.evaluate import aggregate
from swarmflow.gputest import gpu_summary
from swarmflow.parallel import Pool, episode, model_spec, set_controller
from swarmflow.policy import ActorCritic


def test_the_gpu_test_scores_like_the_original_simulator():
    torch.manual_seed(0)
    model = ActorCritic(separate_critic=True, residual=True, memory=8)
    torch.nn.init.zeros_(model.actor.weight)  # steers to its slot and crashes in some flights
    config, scenarios = Config(), ("crossing", "drone_failure")
    fast = gpu_summary(model, config, scenarios, range(3), "cpu")
    with Pool(1) as pool:
        pool.broadcast(set_controller, ("model", model_spec(model)))
        exact = aggregate([r for r, _ in pool.map(episode, [(config, s, k) for s in scenarios for k in range(3)])])
    assert sum(row["failures"] for row in exact.values()) > 0
    for name, row in exact.items():
        for key in ("failures", "events", "recovered_events"):
            assert fast[name][key] == row[key]
        assert fast[name]["mean_slot_rmse_m"] == pytest.approx(row["mean_slot_rmse_m"], abs=0.01)
