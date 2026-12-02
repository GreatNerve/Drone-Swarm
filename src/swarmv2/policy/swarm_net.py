"""Three-branch decentralized swarm policy: ego+wind, Top-K attention and terrain sensors."""
try:
    import torch
    from torch import nn
    from .ego_policy import EgoPolicy
except ImportError:
    torch = None
    nn = object
    EgoPolicy = object


if torch is not None:
    class TopKAttention(nn.Module):
        def __init__(self, neighbor_features=10, hidden=96, heads=2):
            super().__init__()
            self.embed = nn.Linear(neighbor_features, hidden)
            self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
            self.norm = nn.LayerNorm(hidden)

        def forward(self, neighbors):
            batch, drones, count, features = neighbors.shape
            tokens = self.embed(neighbors.reshape(batch * drones, count, features))
            attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
            return self.norm(attended.mean(dim=1)).reshape(batch, drones, -1)


    class TerrainEncoder(nn.Module):
        def __init__(self, rays=80, hidden=96):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(24, 32, 3, padding=1), nn.GELU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, hidden // 2))
            self.ray = nn.Sequential(nn.Linear(rays, hidden), nn.GELU(), nn.Linear(hidden, hidden // 2))
            self.out = nn.Linear(hidden, hidden)

        def forward(self, height_patch, ray_clearances):
            image = self.cnn(height_patch.reshape(-1, 1, *height_patch.shape[-2:]))
            rays = self.ray(ray_clearances.reshape(-1, ray_clearances.shape[-1]))
            return self.out(torch.cat((image, rays), dim=-1)).reshape(*height_patch.shape[:2], -1)


    class SwarmPolicy(nn.Module):
        """Parameter-shared decentralized actor with a CTDE-only privileged critic input."""

        def __init__(self, ego_features=22, neighbor_features=10, hidden=192, top_k=6):
            super().__init__()
            self.top_k = top_k
            self.ego = EgoPolicy(ego_features, hidden)
            self.neighbors = TopKAttention(neighbor_features, hidden // 2)
            self.terrain = TerrainEncoder(hidden=hidden // 2)
            self.fuse = nn.Sequential(nn.Linear(hidden + hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.reference = nn.Linear(3, hidden, bias=False)
            self.alpha = nn.Linear(hidden, 4)
            self.beta = nn.Linear(hidden, 4)
            self.critic = nn.Sequential(nn.Linear(hidden + 8, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))

        def warm_start(self, weights):
            """Initialize the actor to the ego checkpoint's mean CTBR commands."""
            self.ego.load_state_dict(weights)
            for head in (self.alpha, self.beta):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        def forward(self, ego, neighbors, height_patch, ray_clearances, privileged=None, reference_velocity=None):
            ego_hidden = self.ego.trunk(ego)
            neighbor_hidden = self.neighbors(neighbors)
            terrain_hidden = self.terrain(height_patch, ray_clearances)
            fused = self.fuse(torch.cat((ego_hidden, neighbor_hidden, terrain_hidden), dim=-1))
            if reference_velocity is not None:
                fused = fused + self.reference(reference_velocity)
            alpha = torch.nn.functional.softplus(self.ego.alpha(ego_hidden) + self.alpha(fused)) + 1.01
            beta = torch.nn.functional.softplus(self.ego.beta(ego_hidden) + self.beta(fused)) + 1.01
            if privileged is None:
                privileged = torch.zeros(*fused.shape[:-1], 8, device=fused.device, dtype=fused.dtype)
            value = self.critic(torch.cat((fused, privileged), dim=-1)).squeeze(-1)
            return torch.distributions.Beta(4.0 * alpha, 4.0 * beta), value
else:
    class SwarmPolicy:
        def __init__(self, *args, **kwargs):
            raise ImportError("SwarmPolicy requires PyTorch")
