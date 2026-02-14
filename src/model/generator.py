"""
ACTGAN Generator network.

The generator maps a random noise vector (optionally concatenated with a
conditional vector) to a synthetic data row.  It uses residual layers with
batch normalization and ReLU activations for stable gradient flow.

Mirrors ``gretel_synthetics.actgan.actgan.Generator``.
"""

from typing import Sequence

import torch
from torch import nn


class Residual(nn.Module):
    """Residual block: Linear -> BatchNorm -> ReLU, with skip connection.

    Args:
        input_dim: Input feature dimension.
        output_dim: Output feature dimension.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.bn = nn.BatchNorm1d(output_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn(self.fc(x)))
        return torch.cat([out, x], dim=1)


class Generator(nn.Module):
    """ACTGAN generator with residual layers.

    Architecture::

        noise (+cond) -> [Residual(dim_i) for dim_i in generator_dim] -> Linear(data_dim)

    Each residual block concatenates its output with its input, so the
    feature dimension grows at each layer.

    Args:
        embedding_dim: Dimension of the noise input vector.
        generator_dim: Sequence of hidden-layer widths.
        data_dim: Total encoded output dimension (sum of all column encodings).
    """

    def __init__(
        self,
        embedding_dim: int,
        generator_dim: Sequence[int],
        data_dim: int,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = embedding_dim
        for layer_dim in generator_dim:
            layers.append(Residual(dim, layer_dim))
            dim += layer_dim
        layers.append(nn.Linear(dim, data_dim))
        self.seq = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seq(x)
