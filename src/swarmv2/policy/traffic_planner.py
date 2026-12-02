"""Learned lateral and vertical offsets from local traffic tracks."""
import torch
from torch import nn

from ..controllers.traffic import FEATURES
from ..io.files import load_torch

STAGE = "traffic_planner"


class TrafficPlanner(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2))

    @torch.inference_mode()
    def offsets(self, inputs):
        features = torch.as_tensor(inputs, device=self[0].weight.device)
        return self(features).cpu().numpy()


def load_planner(path, device):
    saved = load_torch(path)
    if saved.get("stage") != STAGE:
        raise ValueError("expected a checkpoint from the Swarm-V2 traffic planner trainer")
    planner = TrafficPlanner().to(device).eval()
    planner.load_state_dict(saved["model"])
    return planner
