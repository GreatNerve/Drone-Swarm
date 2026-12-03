import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .config import Config
from .files import load_torch

CHECKPOINT_FORMATS = ("swarmflow-v1", "swarmflow-v2", "swarmflow-v3", "swarmflow-v4")
CHECKPOINT_FORMAT = "swarmflow-v4"
# Deployment files from `swarmflow quantize`: the actor alone, at a chosen precision.
ACTOR_FORMAT = "swarmflow-v4-actor"
OBSERVATION_KEYS = ("self", "neighbors", "obstacles")
DRONE_RADIUS_M = Config().radius
THREAT_HORIZON_S = 3.0
THREAT_QUERIES = 4
BASE_GAIN = 1.8  # SlotController's slot gain
BASE_SPEED = Config().max_speed


def slot_base(own):
    """Pre-tanh action of SlotController (fly to the slot, no avoidance); a residual policy learns what to add."""
    command = own[..., 6:9] + BASE_GAIN * own[..., :3]
    command = command / command.norm(dim=-1, keepdim=True).clamp(min=BASE_SPEED)
    return command.clamp(-0.95, 0.95).atanh()


def stack_observations(observations):
    return {key: np.stack([o[key] for o in observations.values()]) for key in OBSERVATION_KEYS}


def stack_teams(teams):
    """Stack several environments' observation dicts; rows stay grouped by environment, then drone."""
    return {key: np.stack([o[key] for team in teams for o in team.values()]) for key in OBSERVATION_KEYS}


def tensors(observations, device="cpu"):
    return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in observations.items()}


class SetEncoder(nn.Module):
    """Masked attention pooling over neighbour or object rows.

    With gap_features each row also gets its surface gap, a proximity term and its closing speed,
    so decisions that switch at a few tens of centimetres of clearance do not have to be derived
    from centre positions scaled by the 7 m sensor range.

    With threat_features each row also gets its time to closest approach and the surface gap at that
    moment (constant relative velocity), and THREAT_QUERIES learned queries pool the set, so a second
    object closing in is not averaged away behind the one being dodged.
    """

    def __init__(self, width=64, gap_features=False, threat_features=False):
        super().__init__()
        if threat_features and not gap_features:
            raise ValueError("threat_features needs gap_features")
        self.gap_features = gap_features
        self.threat_features = threat_features
        inputs = 7 + (3 if gap_features else 0) + (3 if threat_features else 0)
        self.net = nn.Sequential(nn.Linear(inputs, width // 2), nn.Tanh(),
                                 nn.Linear(width // 2, width), nn.Tanh())
        queries = THREAT_QUERIES if threat_features else 1
        self.query = nn.Parameter(torch.zeros(1, queries, width))
        if threat_features:
            # Distinct starting queries, or all of them would attend identically.
            nn.init.normal_(self.query, std=0.5)
            self.merge = nn.Sequential(nn.Linear(queries * width, width), nn.Tanh())
        self.attn = nn.MultiheadAttention(width, max(2, width // 32), batch_first=True)

    def forward(self, rows):
        mask = rows[..., 7]
        features = rows[..., :7] / rows.new_tensor([7, 7, 7, 6, 6, 6, 1.5])
        if self.gap_features:
            relative, velocity = rows[..., :3], rows[..., 3:6]
            distance = relative.norm(dim=-1).clamp(min=1e-6)
            gap = distance - rows[..., 6] - DRONE_RADIUS_M
            closing = -(relative * velocity).sum(-1) / distance
            features = torch.cat((features, torch.stack(
                (gap / 2.0, torch.exp(-gap.clamp(min=0.0) / 0.3), closing / 3.0), dim=-1)), dim=-1)
        if self.threat_features:
            ttc = (-(relative * velocity).sum(-1) / (velocity * velocity).sum(-1).clamp(min=1e-6))
            ttc = ttc.clamp(0.0, THREAT_HORIZON_S)
            approach = (relative + velocity * ttc.unsqueeze(-1)).norm(dim=-1) - rows[..., 6] - DRONE_RADIUS_M
            features = torch.cat((features, torch.stack(
                (ttc / THREAT_HORIZON_S, approach / 2.0, torch.exp(-approach.clamp(min=0.0) / 0.3)), dim=-1)), dim=-1)
        encoded = self.net(features)
        padding = mask == 0
        empty = padding.all(-1)
        if empty.any():
            padding = padding.clone()
            padding[empty] = False
        pooled, _ = self.attn(self.query.expand(encoded.size(0), -1, -1), encoded, encoded,
                              key_padding_mask=padding, need_weights=False)
        out = self.merge(pooled.flatten(1)) if self.threat_features else pooled.squeeze(1)
        return torch.where(empty.unsqueeze(-1), out.new_zeros(out.shape), out)


class Encoder(nn.Module):
    """Self MLP plus masked attention pooling over neighbors and obstacles, reduced to `width` features."""

    def __init__(self, width=64, gap_features=False, threat_features=False):
        super().__init__()
        self.own = nn.Sequential(nn.Linear(17, width), nn.Tanh())
        self.neighbors = SetEncoder(width, gap_features, threat_features)
        self.obstacles = SetEncoder(width, gap_features, threat_features)
        self.trunk = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.Tanh(), nn.Linear(2 * width, width), nn.Tanh())

    def encode(self, observation):
        own = observation["self"]
        scale = own.new_tensor([5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 10, 1])
        encoded = torch.cat((self.own(own / scale), self.neighbors(observation["neighbors"]),
                             self.obstacles(observation["obstacles"])), dim=-1)
        return self.trunk(encoded)


class ActorCritic(Encoder):
    """Shared per-drone policy. With separate_critic the value function has its own encoder,
    so value-loss gradients cannot overwrite the features the actor relies on."""

    def __init__(self, central_critic=False, separate_critic=False, init_log_std=-1.0, width=64,
                 min_log_std=-5.0, gap_features=False, threat_features=False, residual=False):
        super().__init__(width, gap_features, threat_features)
        self.residual = residual
        self.central_critic = central_critic
        self.separate_critic = separate_critic
        self.width = width
        self.min_log_std = min_log_std
        self.gap_features = gap_features
        self.threat_features = threat_features
        self.actor = nn.Linear(width, 3)
        self.critic = nn.Linear(width, 1)
        if central_critic:
            self.central = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.log_std = nn.Parameter(torch.full((3,), float(init_log_std)))
        self.critic_encoder = Encoder(width, gap_features, threat_features) if separate_critic else None
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    def network_spec(self):
        return {"width": self.width, "min_log_std": float(self.min_log_std), "gap_features": self.gap_features,
                "threat_features": self.threat_features, "residual": self.residual}

    def act_from_hidden(self, hidden, own=None):
        raw = self.actor(hidden)
        return raw + slot_base(own) if self.residual else raw

    def value_local(self, hidden):
        return self.critic(hidden).squeeze(-1)

    def value_central(self, hidden, n_agents):
        pooled = hidden.reshape(-1, n_agents, hidden.size(-1)).mean(1)
        return self.central(pooled).expand(-1, n_agents).reshape(-1)

    def _value(self, hidden, n_agents=None):
        if self.central_critic:
            return self.value_central(hidden, n_agents or hidden.size(0))
        return self.value_local(hidden)

    def _critic_hidden(self, observation, actor_hidden):
        return self.critic_encoder.encode(observation) if self.separate_critic else actor_hidden

    def forward(self, observation, n_agents=None):
        hidden = self.encode(observation)
        return self.act_from_hidden(hidden, observation["self"]), self._value(self._critic_hidden(observation, hidden), n_agents)

    def act(self, observation):
        """Deterministic action in [-1, 1]: the squashed mean, as used for evaluation and viewing."""
        return self.act_from_hidden(self.encode(observation), observation["self"]).tanh()

    def value(self, observation, n_agents=None):
        hidden = self.critic_encoder.encode(observation) if self.separate_critic else self.encode(observation)
        return self._value(hidden, n_agents)

    def critic_parameters(self):
        modules = [self.critic]
        if self.separate_critic:
            modules.append(self.critic_encoder)
        if self.central_critic:
            modules.append(self.central)
        return [p for module in modules for p in module.parameters()]

    def actor_parameters(self):
        critic = {id(p) for p in self.critic_parameters()}
        return [p for p in self.parameters() if id(p) not in critic]

    def distribution(self, observation, n_agents=None):
        hidden = self.encode(observation)
        value = self._value(self._critic_hidden(observation, hidden), n_agents)
        return Normal(self.act_from_hidden(hidden, observation["self"]), self.log_std.clamp(self.min_log_std, 1).exp()), value

    @staticmethod
    def log_probability(distribution, raw):
        correction = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return (distribution.log_prob(raw) - correction).sum(-1)

    def sample(self, observation, n_agents=None):
        distribution, value = self.distribution(observation, n_agents)
        raw = distribution.sample()
        return raw.tanh(), raw, self.log_probability(distribution, raw), value

    def evaluate(self, observation, raw, n_agents=None):
        distribution, value = self.distribution(observation, n_agents)
        return self.log_probability(distribution, raw), distribution.entropy().sum(-1), value


class ActorOnly(Encoder):
    """The deployed part of ActorCritic: encoder and action head, without critic or exploration noise."""

    def __init__(self, width=64, gap_features=False, threat_features=False, residual=False, **_):
        super().__init__(width, gap_features, threat_features)
        self.residual = residual
        self.width = width
        self.gap_features = gap_features
        self.threat_features = threat_features
        self.actor = nn.Linear(width, 3)

    def act(self, observation):
        raw = self.actor(self.encode(observation))
        return (raw + slot_base(observation["self"]) if self.residual else raw).tanh()


class ModelController:
    """Drives a team with the deterministic policy of an in-memory model."""

    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device

    def __call__(self, observations):
        with torch.no_grad():
            action = self.model.act(tensors(stack_observations(observations), self.device))
        return dict(zip(observations, action.cpu().numpy()))


class LearnedController:
    def __init__(self, path):
        data = load_torch(Path(path))
        if data.get("format") == ACTOR_FORMAT:
            from .quantize import load_actor
            self.model = load_actor(data)
            self.config = Config(**data["config"])
            self.metadata = {k: v for k, v in data.items() if k not in ("weights", "scales")}
            self.controller = ModelController(self.model)
            return
        if data.get("format") not in CHECKPOINT_FORMATS:
            raise ValueError("Unsupported checkpoint format")
        self.config = Config(**data["config"])
        training = data.get("training") or {}
        central = bool(data.get("central_critic", training.get("central_critic", False)))
        separate = bool(data.get("separate_critic", False))
        self.model = ActorCritic(central_critic=central, separate_critic=separate, **(data.get("network") or {}))
        try:
            self.model.load_state_dict(data["model"])
        except RuntimeError as error:
            raise ValueError("Checkpoint weights do not match this policy architecture") from error
        self.model.eval()
        self.metadata = {k: v for k, v in data.items() if k != "model" and k != "optimizer"}
        self.controller = ModelController(self.model)

    def __call__(self, observations):
        return self.controller(observations)
