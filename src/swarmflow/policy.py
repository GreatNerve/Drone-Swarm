import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .config import Config
from .files import load_torch
from .tracker import Trackers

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

    With slot_features each row also says how and when it will pass this drone and this drone's slot, so the drone
    can tell whether flying back to its slot is safe.
    """

    def __init__(self, width=64, gap_features=False, threat_features=False, slot_features=False):
        super().__init__()
        if threat_features and not gap_features:
            raise ValueError("threat_features needs gap_features")
        self.slot_features = slot_features
        self.gap_features = gap_features
        self.threat_features = threat_features
        inputs = 7 + (3 if gap_features else 0) + (3 if threat_features else 0) + (9 if slot_features else 0)
        self.net = nn.Sequential(nn.Linear(inputs, width // 2), nn.Tanh(),
                                 nn.Linear(width // 2, width), nn.Tanh())
        queries = THREAT_QUERIES if threat_features else 1
        self.query = nn.Parameter(torch.zeros(1, queries, width))
        if threat_features:
            # Distinct starting queries, or all of them would attend identically.
            nn.init.normal_(self.query, std=0.5)
            self.merge = nn.Sequential(nn.Linear(queries * width, width), nn.Tanh())
        self.attn = nn.MultiheadAttention(width, max(2, width // 32), batch_first=True)
        self.register_buffer("scale", torch.tensor([7., 7, 7, 6, 6, 6, 1.5]), persistent=False)

    def _attend(self, encoded, padding):
        """self.attn(query, encoded, encoded, key_padding_mask=padding), without its overhead for short rows."""
        attn, width = self.attn, encoded.size(-1)
        heads = (attn.num_heads, width // attn.num_heads)
        query = F.linear(self.query, attn.in_proj_weight[:width], attn.in_proj_bias[:width])
        key, value = F.linear(encoded, attn.in_proj_weight[width:], attn.in_proj_bias[width:]).chunk(2, -1)
        query, key, value = (x.unflatten(-1, heads).transpose(1, 2) for x in (query, key, value))
        scores = (query / math.sqrt(heads[1])) @ key.transpose(-1, -2)
        weights = scores.masked_fill(padding[:, None, None], float("-inf")).softmax(-1)
        return attn.out_proj((weights @ value).transpose(1, 2).flatten(2))

    @staticmethod
    def _pass(relative, velocity, radius):
        """Offset, time and surface gap at the closest moment of a straight pass."""
        ttc = (-(relative * velocity).sum(-1) / (velocity * velocity).sum(-1).clamp(min=1e-6)).clamp(0.0, THREAT_HORIZON_S)
        miss = relative + velocity * ttc.unsqueeze(-1)
        return miss, ttc, miss.norm(dim=-1) - radius - DRONE_RADIUS_M

    def forward(self, rows, own=None):
        mask = rows[..., 7]
        features = rows[..., :7] / self.scale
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
        if self.slot_features:
            relative, velocity, own = rows[..., :3], rows[..., 3:6], own.unsqueeze(-2)
            miss, _, _ = self._pass(relative, velocity, rows[..., 6])
            slot_miss, ttc, gap = self._pass(relative - own[..., :3], velocity + own[..., 3:6] - own[..., 6:9], rows[..., 6])
            features = torch.cat((features, miss.clamp(-2.0, 2.0) / 2.0, slot_miss.clamp(-2.0, 2.0) / 2.0, torch.stack(
                (ttc / THREAT_HORIZON_S, (gap / 2.0).clamp(max=2.0), torch.exp(-gap.clamp(min=0.0) / 0.3)), dim=-1)), dim=-1)
        encoded = self.net(features)
        padding = mask == 0
        empty = padding.all(-1)
        padding = padding & ~empty.unsqueeze(-1)
        pooled = self._attend(encoded, padding)
        out = self.merge(pooled.flatten(1)) if self.threat_features else pooled.squeeze(1)
        return torch.where(empty.unsqueeze(-1), out.new_zeros(out.shape), out)


class Encoder(nn.Module):
    """Self MLP plus masked attention pooling over neighbors and obstacles, reduced to `width` features."""

    def __init__(self, width=64, gap_features=False, threat_features=False, slot_features=False):
        super().__init__()
        self.own = nn.Sequential(nn.Linear(17, width), nn.Tanh())
        self.neighbors = SetEncoder(width, gap_features, threat_features)
        self.obstacles = SetEncoder(width, gap_features, threat_features, slot_features)
        self.trunk = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.Tanh(), nn.Linear(2 * width, width), nn.Tanh())
        self.register_buffer("scale", torch.tensor([5., 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 10, 1]), persistent=False)

    def encode(self, observation):
        own = observation["self"]
        encoded = torch.cat((self.own(own / self.scale), self.neighbors(observation["neighbors"]),
                             self.obstacles(observation["obstacles"], own)), dim=-1)
        return self.trunk(encoded)


class Actor(Encoder):
    """Encoder and action head. With memory, a small GRU remembers earlier steps and adds its own correction."""

    def __init__(self, width, gap_features, threat_features, residual, memory, slot_features=False, quiet=0.0, hold=0):
        super().__init__(width, gap_features, threat_features, slot_features)
        self.slot_features = slot_features
        self.hold = hold  # steps a vanished object or neighbour is remembered in flight (see tracker.py)
        self.quiet = quiet  # learned corrections much smaller than this hardly count, so calm flight stays exact
        self.width = width
        self.gap_features = gap_features
        self.threat_features = threat_features
        self.residual = residual
        self.memory = memory
        self.actor = nn.Linear(width, 3)

    def _add_memory(self):
        if self.memory:
            self.recall = nn.GRUCell(self.width, self.memory)
            self.remember = nn.Linear(self.memory, 3)
            nn.init.zeros_(self.remember.weight)
            nn.init.zeros_(self.remember.bias)

    def act_from_hidden(self, hidden, own=None, state=None):
        raw = self.actor(hidden)
        if state is not None:
            raw = raw + self.remember(state)
        if self.quiet:
            size, limit = raw.square().sum(-1, keepdim=True), self.quiet ** 2
            raw = raw * (size + 0.1 * limit) / (size + limit)
        return raw + slot_base(own) if self.residual else raw

    def act_step(self, observation, state=None):
        """Pre-tanh action and the memory for the next step (None without memory); state None starts a flight."""
        hidden = self.encode(observation)
        state = self.recall(hidden, state) if self.memory else None
        return self.act_from_hidden(hidden, observation["self"], state), state

    def act(self, observation):
        """Deterministic action in [-1, 1]: the squashed mean, as used for evaluation and viewing."""
        return self.act_step(observation)[0].tanh()


class ActorCritic(Actor):
    """Shared per-drone policy. With separate_critic the value function has its own encoder,
    so value-loss gradients cannot overwrite the features the actor relies on."""

    def __init__(self, central_critic=False, separate_critic=False, init_log_std=-1.0, width=64,
                 min_log_std=-5.0, gap_features=False, threat_features=False, residual=False, memory=0,
                 slot_features=False, quiet=0.0, hold=0):
        super().__init__(width, gap_features, threat_features, residual, memory, slot_features, quiet, hold)
        self.central_critic = central_critic
        self.separate_critic = separate_critic
        self.min_log_std = min_log_std
        self.critic = nn.Linear(width, 1)
        if central_critic:
            self.central = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.log_std = nn.Parameter(torch.full((3,), float(init_log_std)))
        self.critic_encoder = Encoder(width, gap_features, threat_features, slot_features) if separate_critic else None
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)
        self._add_memory()

    def network_spec(self):
        return {"width": self.width, "min_log_std": float(self.min_log_std), "gap_features": self.gap_features,
                "threat_features": self.threat_features, "residual": self.residual, "memory": self.memory,
                "slot_features": self.slot_features, "quiet": float(self.quiet), "hold": int(self.hold)}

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


class ActorOnly(Actor):
    """The deployed part of ActorCritic: encoder and action head, without critic or exploration noise."""

    def __init__(self, width=64, gap_features=False, threat_features=False, residual=False, memory=0,
                 slot_features=False, quiet=0.0, hold=0, **_):
        super().__init__(width, gap_features, threat_features, residual, memory, slot_features, quiet, hold)
        self._add_memory()


def without_broken_readings(batch, last=None):
    """Object and neighbour rows with a non-finite number count as not seen; own readings repeat the last good ones."""
    clean = {}
    for key, rows in batch.items():
        good = torch.isfinite(rows)
        if good.all():
            clean[key] = rows
        elif key == "self":
            before = last if last is not None and last.shape == rows.shape else torch.zeros_like(rows)
            clean[key] = torch.where(good, rows, before)
        else:
            clean[key] = torch.where(good.all(-1, keepdim=True), rows, torch.zeros_like(rows))
    return clean


class ModelController:
    """Drives a team with the deterministic policy of an in-memory model. A model's memory clears when a flight
    starts (time left is 1)."""

    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.state, self.own = None, None
        self.trackers = Trackers(getattr(model, "hold", 0), Config().dt)

    def __call__(self, observations):
        batch = without_broken_readings(tensors(stack_observations(observations), self.device), self.own)
        self.own = batch["self"]
        if self.state is not None and (len(self.state) != len(batch["self"]) or (batch["self"][:, 16] >= 1).any()):
            self.state = None
        if (batch["self"][:, 16] >= 1).any():
            self.trackers.reset()
        batch = self.trackers(batch)
        with torch.no_grad():
            raw, self.state = self.model.act_step(batch, self.state)
            action = raw.tanh()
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
