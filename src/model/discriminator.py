"""
ACTGAN Discriminator network with PacGAN support.

The discriminator receives *pac* concatenated real-or-fake samples and
outputs a single scalar indicating how "real" the combined group is.
This PacGAN trick helps training stability.

Mirrors ``gretel_synthetics.actgan.actgan.Discriminator``.
"""

from typing import Sequence

import torch
from torch import nn


class Discriminator(nn.Module):
    """PacGAN-style discriminator with dropout.

    Architecture::

        input (data_dim * pac) -> [Linear -> LeakyReLU -> Dropout] * len(dims) -> Linear(1)

    Args:
        input_dim: Encoded data dimension for a single sample.
        discriminator_dim: Sequence of hidden-layer widths.
        pac: Number of samples packed per discriminator input.
    """

    def __init__(
        self,
        input_dim: int,
        discriminator_dim: Sequence[int],
        pac: int = 10,
    ) -> None:
        super().__init__()
        self.pac = pac
        dim = input_dim * pac

        layers: list[nn.Module] = []
        for layer_dim in discriminator_dim:
            layers.extend([
                nn.Linear(dim, layer_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.5),
            ])
            dim = layer_dim

        layers.append(nn.Linear(dim, 1))
        self.seq = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape ``(batch_size, data_dim)``.  The batch
                dimension must be divisible by ``pac``.  Rows are reshaped
                into groups of ``pac`` before feeding to the network.

        Returns:
            Tensor of shape ``(batch_size // pac, 1)`` with discriminator scores.
        """
        batch = x.size(0)
        x = x.view(batch // self.pac, -1)
        return self.seq(x)

    def calc_gradient_penalty(
        self,
        real_data: torch.Tensor,
        fake_data: torch.Tensor,
        device: str,
        lambda_: float = 10.0,
    ) -> torch.Tensor:
        """Compute the WGAN-GP gradient penalty.

        Args:
            real_data: Real encoded samples.
            fake_data: Fake encoded samples (same shape as *real_data*).
            device: ``'cpu'`` or ``'cuda'``.
            lambda_: Penalty coefficient.

        Returns:
            Scalar gradient penalty tensor.
        """
        alpha = torch.rand(real_data.size(0), 1, device=device)
        alpha = alpha.expand_as(real_data)

        interpolates = alpha * real_data + (1 - alpha) * fake_data
        interpolates = interpolates.requires_grad_(True)

        d_interpolates = self(interpolates)

        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * lambda_
        return gradient_penalty
