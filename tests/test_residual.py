import numpy as np
import pytest
import torch

from swarmflow.baseline import SlotController
from swarmflow.config import Config
from swarmflow.env import SwarmEnv
from swarmflow.policy import ActorCritic, ActorOnly, ModelController, SetEncoder, stack_observations, tensors


def _residual_model():
    model = ActorCritic(separate_critic=True, width=32, residual=True).eval()
    torch.nn.init.zeros_(model.actor.weight)
    return model


def test_untrained_residual_policy_steers_to_its_slot():
    config = Config()
    env = SwarmEnv(config, "agile_leader")
    observations, _ = env.reset(seed=3)
    learned, slot = ModelController(_residual_model()), SlotController(config)
    for _ in range(40):
        expected, action = slot(observations), learned(observations)
        for agent in observations:
            np.testing.assert_allclose(action[agent], expected[agent], atol=0.02)
        observations, *_ = env.step(action)


def test_sampling_and_the_deployed_actor_use_the_same_base():
    env = SwarmEnv(Config(), "hold")
    observations, _ = env.reset(seed=1)
    batch = tensors(stack_observations(observations), "cpu")
    batch["self"][:, :3] += 0.5
    model = ActorCritic(separate_critic=True, width=32, residual=True).eval()
    deployed = ActorOnly(**model.network_spec())
    deployed.load_state_dict({k: v for k, v in model.state_dict().items() if k in deployed.state_dict()})
    with torch.no_grad():
        torch.testing.assert_close(model.distribution(batch)[0].mean.tanh(), model.act(batch))
        torch.testing.assert_close(model(batch)[0].tanh(), model.act(batch))
        torch.testing.assert_close(deployed.act(batch), model.act(batch))


def test_residual_is_off_for_older_checkpoints():
    old = {"width": 32, "min_log_std": -3.0, "gap_features": False, "threat_features": False}
    assert ActorCritic(separate_critic=True, **old).residual is False
    assert ActorCritic(separate_critic=True, width=32, residual=True).network_spec()["residual"] is True


@pytest.mark.parametrize("goal", [0.0, 100.0])
def test_base_is_finite_at_the_speed_limit(goal):
    model = _residual_model()
    own = torch.zeros(1, 17)
    own[:, 0] = goal
    rows = torch.zeros(1, 6, 8)
    with torch.no_grad():
        action = model.act({"self": own, "neighbors": rows, "obstacles": rows})
    assert torch.isfinite(action).all() and float(action.abs().max()) < 1


def test_attention_pooling_equals_the_torch_module():
    torch.manual_seed(0)
    pool = SetEncoder(64, gap_features=True, threat_features=True).eval()
    encoded, padding = torch.randn(5, 6, 64), torch.rand(5, 6) > 0.6
    padding[:, 0] = False
    with torch.no_grad():
        expected, _ = pool.attn(pool.query.expand(5, -1, -1), encoded, encoded, key_padding_mask=padding)
        torch.testing.assert_close(pool._attend(encoded, padding), expected)
