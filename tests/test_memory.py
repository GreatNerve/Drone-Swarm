import numpy as np
import pytest
import torch

from swarmflow import quantize
from swarmflow.config import Config
from swarmflow.env import SwarmEnv
from swarmflow.policy import CHECKPOINT_FORMAT, ActorCritic, ModelController
from swarmflow.train import train


def _model(memory=32):
    torch.manual_seed(0)
    model = ActorCritic(separate_critic=True, width=32, gap_features=True, threat_features=True, residual=True,
                        memory=memory).eval()
    if memory:
        torch.nn.init.normal_(model.remember.weight, std=0.3)
    return model


def _fly(controller, seed, steps=15):
    env = SwarmEnv(Config(), "crossing")
    observations, _ = env.reset(seed=seed)
    flown = []
    for _ in range(steps):
        actions = controller(observations)
        flown.append(np.stack(list(actions.values())))
        observations, *_ = env.step(actions)
    return np.stack(flown)


def test_memory_changes_later_actions_and_clears_at_every_new_flight():
    model = _model()
    controller = ModelController(model)
    first, again = _fly(controller, 3), _fly(controller, 3)
    np.testing.assert_allclose(first, again)
    env = SwarmEnv(Config(), "crossing")
    observations, _ = env.reset(seed=3)
    controller(observations)
    for _ in range(5):
        observations, *_ = env.step(controller(observations))
    remembered, forgetful = controller(observations), ModelController(model)(observations)
    assert max(np.abs(remembered[a] - forgetful[a]).max() for a in observations) > 1e-3


def test_models_without_memory_keep_their_weights_and_spec():
    model = _model(memory=0)
    assert not any(k.startswith(("recall", "remember")) for k in model.state_dict())
    assert ActorCritic(separate_critic=True, width=32).network_spec()["memory"] == 0


def test_untrained_memory_flies_exactly_like_no_memory():
    torch.manual_seed(1)
    plain = ActorCritic(separate_critic=True, width=32, residual=True).eval()
    with_memory = ActorCritic(separate_critic=True, width=32, residual=True, memory=32).eval()
    with_memory.load_state_dict(plain.state_dict(), strict=False)
    np.testing.assert_allclose(_fly(ModelController(with_memory), 5), _fly(ModelController(plain), 5))


@pytest.mark.parametrize("variant,limit", [("fp32", 1e-6), ("fp16", 0.02), ("int8", 0.15)])
def test_exported_memory_models_act_the_same(variant, limit):
    model = _model()
    data = {"format": CHECKPOINT_FORMAT, "model": model.state_dict(), "network": model.network_spec(), "config": {}}
    actor = quantize.load_actor(quantize.build_variant(data, variant))
    assert actor.memory == 32
    env = SwarmEnv(Config(), "crossing")
    observations, _ = env.reset(seed=3)
    original, exported = ModelController(model), ModelController(actor)
    for _ in range(15):
        expected, action = original(observations), exported(observations)
        assert max(np.abs(expected[a] - action[a]).max() for a in observations) <= limit
        observations, *_ = env.step(expected)


def test_ppo_training_refuses_memory_models(tmp_path):
    model = _model()
    path = tmp_path / "memory.pt"
    torch.save({"format": CHECKPOINT_FORMAT, "model": model.state_dict(), "network": model.network_spec(),
                "config": Config(drones=4, duration=.2).to_dict(), "separate_critic": True, "training": {}}, path)
    with pytest.raises(ValueError, match="memory"):
        train(Config(drones=4, duration=.2), ["hold"], total_steps=8, output=tmp_path / "again", resume=path)
