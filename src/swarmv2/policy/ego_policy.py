"""Mode-conditioned Beta-CTBR policy and critic."""
try:
    import torch
    from torch import nn
    import torch.nn.functional as functional
except ImportError:
    torch = None
    nn = object
    functional = None

RATE_LIMIT = 8.0


if torch is not None:
    class EgoPolicy(nn.Module):
        """Shared ego/wind MLP that emits an independent Beta distribution for each CTBR channel."""

        def __init__(self, features=22, hidden=192):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Linear(hidden, hidden), nn.GELU())
            self.alpha = nn.Linear(hidden, 4)
            self.beta = nn.Linear(hidden, 4)
            self.value = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))

        def distribution(self, features):
            hidden = self.trunk(features)
            alpha = functional.softplus(self.alpha(hidden)) + 1.01
            beta = functional.softplus(self.beta(hidden)) + 1.01
            return torch.distributions.Beta(alpha, beta), self.value(hidden).squeeze(-1)

        @staticmethod
        def to_ctbr(unit_action):
            collective = unit_action[..., :1]
            rates = (2.0 * unit_action[..., 1:] - 1.0) * RATE_LIMIT
            return torch.cat((collective, rates), dim=-1)

        def act(self, features, deterministic=False):
            distribution, value = self.distribution(features)
            sample = distribution.mean if deterministic else distribution.rsample()
            action = self.to_ctbr(sample)
            log_prob = distribution.log_prob(torch.clamp(sample, 1e-6, 1 - 1e-6)).sum(-1)
            log_prob = log_prob - torch.log(torch.as_tensor(RATE_LIMIT, device=log_prob.device)).sum() * 3
            return action, sample, log_prob, value

        def evaluate(self, features, unit_action):
            distribution, value = self.distribution(features)
            log_prob = distribution.log_prob(torch.clamp(unit_action, 1e-6, 1 - 1e-6)).sum(-1)
            log_prob = log_prob - torch.log(torch.as_tensor(RATE_LIMIT, device=log_prob.device)).sum() * 3
            return log_prob, value, distribution.entropy().sum(-1)
else:
    class EgoPolicy:
        def __init__(self, *args, **kwargs):
            raise ImportError("EgoPolicy requires PyTorch")
