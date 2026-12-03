"""Three-layer MLP of the paper: 1600 -> 2000 (ReLU) -> 100 (softmax)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """Fully connected network; forward returns pre-softmax logits."""

    def __init__(self, input_size: int = 1600, hidden_size: int = 2000,
                 output_size: int = 100, weight_init: str = "pytorch_default",
                 bias_init: str = "pytorch_default"):
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.output_size)
        self.apply_initialization(weight_init, bias_init)

    def apply_initialization(self, weight_init: str, bias_init: str):
        for layer in (self.fc1, self.fc2):
            if weight_init == "pytorch_default":
                pass
            elif weight_init == "he_normal":
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            elif weight_init == "xavier_normal":
                nn.init.xavier_normal_(layer.weight)
            elif weight_init == "normal_0.05":
                nn.init.normal_(layer.weight, mean=0.0, std=0.05)
            elif weight_init == "normal_0.01":
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            else:
                raise ValueError(f"Unknown weight_init: {weight_init}")
            if bias_init == "pytorch_default":
                pass
            elif bias_init == "zeros":
                nn.init.zeros_(layer.bias)
            else:
                raise ValueError(f"Unknown bias_init: {bias_init}")

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

    def hidden_activations(self, x):
        return torch.relu(self.fc1(x))

    def W2(self) -> np.ndarray:
        """Hidden->output weight matrix, shape (output_size, hidden_size)."""
        return self.fc2.weight.detach().cpu().numpy().astype(np.float64)

    def W1(self) -> np.ndarray:
        return self.fc1.weight.detach().cpu().numpy().astype(np.float64)


def softmax_np(logits):
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


__all__ = ["MLP", "softmax_np"]