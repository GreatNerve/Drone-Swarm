"""Shared learned-swarm inference and causal wind observation."""
from pathlib import Path

import torch

from ..io.files import load_torch
from .ego_policy import EgoPolicy
from .swarm_net import SwarmPolicy
from .wind_estimator import FLIGHT_HISTORY_FEATURES, WindEstimator, push_history


class ObservationEncoder:
    def __init__(self, device, keys, estimator=None):
        self.device = device
        self.keys = keys
        self.estimator = estimator
        self.history = None

    def __call__(self, observation, env, *, remember=True):
        tensors = {key: torch.as_tensor(observation[key], dtype=torch.float32, device=self.device)
                   for key in self.keys}
        ego = tensors["ego"]
        if self.estimator is None:
            estimate = torch.zeros_like(ego[..., 15:18])
        else:
            action = torch.as_tensor(env.previous_action, dtype=ego.dtype, device=self.device)
            history = self.history
            if history is None:
                history = ego.new_zeros((*ego.shape[:-1], 16, FLIGHT_HISTORY_FEATURES))
            history = push_history(history, ego, action)
            if remember:
                self.history = history
            estimate = self.estimator(history)
        tensors["ego"] = torch.cat((ego[..., :15], estimate, ego[..., 18:]), dim=-1)
        return tensors


def load_wind(saved, device):
    if "wind" not in saved:
        return None
    estimator = WindEstimator(features=FLIGHT_HISTORY_FEATURES).to(device).eval()
    estimator.load_state_dict(saved["wind"])
    return estimator


def load_swarm(path: Path, device):
    saved = load_torch(path)
    if saved.get("stage") != "swarm_ppo":
        raise ValueError("expected an eight-drone checkpoint produced by the Swarm-V2 trainer")
    policy = SwarmPolicy().to(device).eval()
    policy.load_state_dict(saved["model"])
    return policy, load_wind(saved, device)


class SwarmController:
    """The actor receives local observations and the frozen wind estimate."""

    def __init__(self, policy, estimator, device):
        from ..sim.mission import POLICY_INPUTS

        self.policy = policy
        self.observe = ObservationEncoder(device, tuple(key for key in POLICY_INPUTS if key != "privileged"),
                                          estimator)

    @torch.inference_mode()
    def act(self, env):
        inputs = self.observe(env.observations(), env)
        distribution, _ = self.policy(**inputs)
        return EgoPolicy.to_ctbr(distribution.mean).cpu().numpy()
