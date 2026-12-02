"""Sliding-window wind estimator for attitude/thrust/velocity history."""
from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # NumPy-only evaluation environments can import the rest of the package.
    torch = None
    nn = object


@dataclass
class SlidingWindow:
    history: int = 16
    features: int = 9

    def __post_init__(self):
        self.buffer = None

    def reset(self, batch, drones):
        self.buffer = np.zeros((batch, drones, self.history, self.features), dtype=np.float32)

    def update(self, values):
        values = np.asarray(values, dtype=np.float32)
        if self.buffer is None or self.buffer.shape[:2] != values.shape[:2]:
            self.reset(*values.shape[:2])
        self.buffer = np.concatenate((self.buffer[:, :, 1:], values[:, :, None, :]), axis=2)
        return self.buffer


if torch is not None:
    FLIGHT_HISTORY_FEATURES = 13

    def push_history(history, ego, action):
        """Append body velocity, gravity, rates and the actual previous CTBR command."""
        sample = torch.cat((ego[..., 3:12], action), dim=-1).unsqueeze(-2)
        return torch.cat((history[..., 1:, :], sample), dim=-2)

    class WindEstimator(nn.Module):
        """Two-layer temporal encoder followed by a GRU and a 3-axis wind head."""

        def __init__(self, features=9, hidden=64):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(features, hidden, 3, padding=1), nn.GELU(),
                                      nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU())
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                      nn.Linear(hidden, 3))

        def forward(self, history):
            """history: (B, N, T, F) -> estimated wind (B, N, 3)."""
            batch, drones, steps, features = history.shape
            encoded = self.conv(history.reshape(batch * drones, steps, features).transpose(1, 2))
            _, hidden = self.gru(encoded.transpose(1, 2))
            return self.head(hidden[-1]).reshape(batch, drones, 3)

    def estimate_wind(model, window, sample):
        return model(torch.as_tensor(window.update(sample), dtype=torch.float32))
else:
    class WindEstimator:
        def __init__(self, *args, **kwargs):
            raise ImportError("WindEstimator requires PyTorch")
