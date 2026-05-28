"""BC / SAC policy MLP: 512 -> 256 -> 7 actions."""

from __future__ import annotations

import torch
import torch.nn as nn


class PolicyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 512, hidden2: int = 256, output_dim: int = 7):
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def hidden_activations(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split first hidden layer by modality for CKA (vision vs language halves)."""
        h = torch.relu(self.net[0](x))
        half = h.shape[-1] // 2
        return h[..., :half], h[..., half:]

    def save(self, path: str, condition: str, extra: dict | None = None):
        payload = {
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "condition": condition,
            "extra": extra or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, map_location: str | torch.device = "cpu") -> tuple["PolicyMLP", dict]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(input_dim=payload["input_dim"])
        model.load_state_dict(payload["state_dict"])
        return model, payload
