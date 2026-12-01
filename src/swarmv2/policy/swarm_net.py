"""Layer 2 swarm network: ego MLP (A) + top-K neighbour attention (B) + terrain CNN (C) -> Beta actor, critic.

Every drone runs the same weights (parameter sharing); inputs are (W, D, ...) for any number of drones D.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from swarmv2.config import GRAVITY_MPS2, VehicleConfig
from swarmv2.policy.ego_policy import ctbr_bounds

K_NEIGHBOURS = 6
NEIGHBOUR_FEATURES = 7  # dp (3), dv (3), distance
SENSE_RADIUS_M = 6.0
MASK_SOFTNESS_M = 0.5
# CTBR bounds, shared with the Phase 2 EgoPolicy: collective thrust 0..4 f_max (N) and body rates (rad/s).
ACTION_LOW, ACTION_HIGH = (tuple(b.tolist()) for b in ctbr_bounds())
HOVER_FRACTION = VehicleConfig().mass_kg * GRAVITY_MPS2 / ACTION_HIGH[0]


def to_ctbr(u01):
    low = torch.tensor(ACTION_LOW, device=u01.device, dtype=u01.dtype)
    high = torch.tensor(ACTION_HIGH, device=u01.device, dtype=u01.dtype)
    return low + (high - low) * u01


def neighbour_features(pos, vel, yaw=None, k=K_NEIGHBOURS, radius=SENSE_RADIUS_M, softness=MASK_SOFTNESS_M,
                       alive=None, others=None):
    """Top-k nearest neighbours' relative states (W, D, k, 7) in the heading frame and smooth weights (W, D, k).
    others: optional receiver-side (p, v) estimates of every drone, each (W, D, D, 3) (see sim.comms)."""
    n_w, n_d = pos.shape[:2]
    op, ov = others if others is not None else (pos[:, None].expand(n_w, n_d, n_d, 3), vel[:, None].expand(n_w, n_d, n_d, 3))
    dp = op - pos[:, :, None, :]
    dist = dp.norm(dim=-1)
    invalid = torch.eye(n_d, dtype=torch.bool, device=pos.device).expand(n_w, n_d, n_d)
    if alive is not None:
        invalid = invalid | ~alive[:, None, :].bool()
    dist = dist.masked_fill(invalid, math.inf)
    k_eff = min(k, n_d - 1)
    feats = pos.new_zeros(n_w, n_d, k, NEIGHBOUR_FEATURES)
    weight = pos.new_zeros(n_w, n_d, k)
    if k_eff <= 0:
        return feats, weight
    d_k, idx = dist.topk(k_eff, dim=-1, largest=False)
    gather = idx[..., None].expand(-1, -1, -1, 3)
    rel_p = dp.gather(2, gather)
    rel_v = (ov - vel[:, :, None, :]).gather(2, gather)
    if yaw is not None:
        c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]

        def rotate(v):
            return torch.stack((c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]), -1)
        rel_p, rel_v = rotate(rel_p), rotate(rel_v)
    finite = torch.isfinite(d_k)
    d_safe = torch.where(finite, d_k, torch.full_like(d_k, radius * 4))
    feats[..., :k_eff, :3] = torch.where(finite[..., None], rel_p, 0.0) / radius
    feats[..., :k_eff, 3:6] = torch.where(finite[..., None], rel_v, 0.0) / 5.0
    feats[..., :k_eff, 6] = d_safe / radius
    weight[..., :k_eff] = torch.sigmoid((radius - d_safe) / softness) * finite
    return feats, weight


def mlp(sizes, last_act=True, act=nn.SiLU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if last_act or i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class NeighbourAttention(nn.Module):
    """Self-attention over neighbour tokens, then cross-attention pooling from the ego query; log-weight bias."""

    def __init__(self, ego_width, width=64, heads=4):
        super().__init__()
        self.heads, self.width = heads, width
        self.embed = mlp([NEIGHBOUR_FEATURES, width, width])
        self.self_qkv = nn.Linear(width, 3 * width)
        self.self_out = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.query = nn.Linear(ego_width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.null = nn.Parameter(torch.zeros(1, 1, width))
        self.out = nn.Linear(width, width)

    def _split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.width // self.heads).transpose(1, 2)

    def forward(self, ego_h, feats, weight):
        b, k, _ = feats.shape
        bias = torch.log(weight.clamp_min(1e-6))[:, None, None, :]
        tok = self.embed(feats)
        q, kk, v = self.self_qkv(tok).chunk(3, -1)
        att = F.scaled_dot_product_attention(self._split(q), self._split(kk), self._split(v), attn_mask=bias)
        tok = self.norm1(tok + self.self_out(att.transpose(1, 2).reshape(b, k, self.width)))
        tok = torch.cat((self.null.expand(b, 1, -1), tok), 1)
        bias = torch.cat((bias.new_zeros(b, 1, 1, 1), bias), -1)
        kk, v = self.kv(tok).chunk(2, -1)
        q = self._split(self.query(ego_h)[:, None, :])
        att = F.scaled_dot_product_attention(q, self._split(kk), self._split(v), attn_mask=bias)
        return self.out(att.transpose(1, 2).reshape(b, self.width))


class TerrainEncoder(nn.Module):
    def __init__(self, patch_size=9, n_rays=80, width=64):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(1, 16, 3), nn.SiLU(), nn.Conv2d(16, 32, 3), nn.SiLU(), nn.Flatten())
        side = patch_size - 4
        self.patch_fc = mlp([32 * side * side, width])
        self.rays_fc = mlp([n_rays, width])
        self.fuse = mlp([2 * width, width])

    def forward(self, patch, rays):
        p = self.patch_fc(self.cnn(patch[:, None].clamp(-10.0, 10.0) / 5.0))
        return self.fuse(torch.cat((p, self.rays_fc(rays)), -1))


class Encoder(nn.Module):
    def __init__(self, ego_dim, patch_size, n_rays, width):
        super().__init__()
        self.ego = mlp([ego_dim, width, width], act=nn.ELU)  # same layout as EgoPolicy.actor (BPTT warm start)
        self.nbr = NeighbourAttention(width, width // 2)
        self.terrain = TerrainEncoder(patch_size, n_rays, width // 2)
        self.out_dim = 2 * width

    def forward(self, x):
        n_w, n_d = x["ego"].shape[:2]
        b = n_w * n_d
        h = self.ego(x["ego"].reshape(b, -1))
        nb = self.nbr(h, x["nbr"].reshape(b, K_NEIGHBOURS, -1), x["nbr_w"].reshape(b, K_NEIGHBOURS))
        te = self.terrain(x["patch"].reshape(b, *x["patch"].shape[-2:]), x["rays"].reshape(b, -1))
        return torch.cat((h, nb, te), -1).view(n_w, n_d, -1)


class SwarmNet(nn.Module):
    """x: dict of ego (W,D,E), nbr (W,D,K,7), nbr_w (W,D,K), patch (W,D,9,9), rays (W,D,...); optional alive (W,D)."""

    def __init__(self, ego_dim, patch_size=9, n_rays=80, width=128, action_dim=4, central_critic=False):
        super().__init__()
        self.spec = {"ego_dim": ego_dim, "patch_size": patch_size, "n_rays": n_rays, "width": width,
                     "action_dim": action_dim, "central_critic": central_critic}
        self.actor_enc = Encoder(ego_dim, patch_size, n_rays, width)
        self.critic_enc = Encoder(ego_dim, patch_size, n_rays, width)
        f = self.actor_enc.out_dim
        self.actor = nn.Sequential(mlp([f, width, width]), nn.Linear(width, 2 * action_dim))
        self.central_critic = central_critic
        self.critic = mlp([f * (2 if central_critic else 1), width, width, 1], last_act=False)
        nn.init.zeros_(self.actor[-1].weight)
        # Start at hover like EgoPolicy: Beta(3, 6) thrust (mean m g / c_max), Beta(4.5, 4.5) rates.
        a0 = (9.0 * HOVER_FRACTION,) + (4.5,) * (action_dim - 1)
        b0 = (9.0 * (1 - HOVER_FRACTION),) + (4.5,) * (action_dim - 1)
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.tensor([math.log(math.expm1(x - 1.0)) for x in a0 + b0]))

    def distribution(self, x):
        ab = F.softplus(self.actor(self.actor_enc(x))) + 1.0
        a, b = ab.chunk(2, -1)
        return Beta(a, b)

    def value(self, x):
        h = self.critic_enc(x)
        if self.central_critic:
            alive = x.get("alive")
            w = torch.ones_like(h[..., :1]) if alive is None else alive[..., None].to(h.dtype)
            pooled = (h * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)
            h = torch.cat((h, pooled.expand_as(h)), -1)
        return self.critic(h).squeeze(-1)

    def act(self, x, deterministic=False):
        dist = self.distribution(x)
        u = dist.mean if deterministic else dist.sample()
        u = u.clamp(1e-4, 1 - 1e-4)
        return u, dist.log_prob(u).sum(-1), self.value(x)

    def evaluate(self, x, u):
        dist = self.distribution(x)
        return dist.log_prob(u).sum(-1), dist.entropy().sum(-1), self.value(x)
