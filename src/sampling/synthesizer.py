"""
ACTGANSynthesizer -- core training loop and sampling logic.

Orchestrates:

1. Data transformation (via :class:`DataTransformer`)
2. Conditional sampling setup (via :class:`DataSampler`)
3. Adversarial training of Generator / Discriminator
4. Synthetic data generation from trained Generator

Mirrors ``gretel_synthetics.actgan.actgan.ACTGANSynthesizer``.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import optim

from src.data.transformer import DataTransformer
from src.model.discriminator import Discriminator
from src.model.generator import Generator
from src.sampling.data_sampler import DataSampler
from src.utils.device import determine_device
from src.utils.structures import (
    ColumnType,
    ConditionalVectorType,
    EpochInfo,
)

logger = logging.getLogger(__name__)


class ACTGANSynthesizer:
    """End-to-end ACTGAN synthesizer: fit and sample.

    Args:
        embedding_dim: Noise vector dimension.
        generator_dim: Layer widths for the generator.
        discriminator_dim: Layer widths for the discriminator.
        generator_lr: Generator Adam learning rate.
        generator_decay: Generator Adam weight decay.
        discriminator_lr: Discriminator Adam learning rate.
        discriminator_decay: Discriminator Adam weight decay.
        batch_size: Rows per training step (must be divisible by ``pac``).
        discriminator_steps: Discriminator updates per generator update.
        epochs: Training epochs.
        pac: PacGAN group size.
        cuda: Use GPU if available.
        log_frequency: Log-frequency sampling for conditional vectors.
        verbose: Enable verbose logging.
        binary_encoder_cutoff: Cardinality cutoff for binary encoding.
        cbn_sample_size: Sample size for cluster-based normalization.
        conditional_vector_type: ``SINGLE_DISCRETE`` or ``ANYWAY``.
        conditional_select_column_prob: Column selection probability (ANYWAY).
        reconstruction_loss_coef: Weight of reconstruction loss term.
        epoch_callback: Called with :class:`EpochInfo` after each epoch.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        generator_dim: Sequence[int] = (256, 256),
        discriminator_dim: Sequence[int] = (256, 256),
        generator_lr: float = 2e-4,
        generator_decay: float = 1e-6,
        discriminator_lr: float = 2e-4,
        discriminator_decay: float = 1e-6,
        batch_size: int = 500,
        discriminator_steps: int = 1,
        epochs: int = 300,
        pac: int = 10,
        cuda: bool = True,
        log_frequency: bool = True,
        verbose: bool = False,
        binary_encoder_cutoff: int = 500,
        cbn_sample_size: Optional[int] = 250_000,
        conditional_vector_type: ConditionalVectorType = ConditionalVectorType.SINGLE_DISCRETE,
        conditional_select_column_prob: Optional[float] = None,
        reconstruction_loss_coef: float = 1.0,
        epoch_callback: Optional[Callable[[EpochInfo], None]] = None,
    ) -> None:
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even")
        if batch_size % pac != 0:
            raise ValueError(f"batch_size ({batch_size}) must be divisible by pac ({pac})")

        self.embedding_dim = embedding_dim
        self.generator_dim = tuple(generator_dim)
        self.discriminator_dim = tuple(discriminator_dim)
        self.generator_lr = generator_lr
        self.generator_decay = generator_decay
        self.discriminator_lr = discriminator_lr
        self.discriminator_decay = discriminator_decay
        self.batch_size = batch_size
        self.discriminator_steps = discriminator_steps
        self.epochs = epochs
        self.pac = pac
        self.log_frequency = log_frequency
        self.verbose = verbose
        self.binary_encoder_cutoff = binary_encoder_cutoff
        self.cbn_sample_size = cbn_sample_size
        self.cond_type = conditional_vector_type
        self.cond_col_prob = conditional_select_column_prob
        self.reconstruction_loss_coef = reconstruction_loss_coef
        self.epoch_callback = epoch_callback

        self._device = determine_device() if cuda else "cpu"
        self._transformer: Optional[DataTransformer] = None
        self._generator: Optional[Generator] = None
        self._discriminator: Optional[Discriminator] = None
        self._data_sampler: Optional[DataSampler] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        discrete_columns: Optional[Sequence[str]] = None,
    ) -> None:
        """Fit the ACTGAN model on *data*.

        Args:
            data: Training DataFrame.
            discrete_columns: Names of categorical columns.
        """
        logger.info("Fitting DataTransformer...")
        self._transformer = DataTransformer(
            binary_encoder_cutoff=self.binary_encoder_cutoff,
            cbn_sample_size=self.cbn_sample_size,
            verbose=self.verbose,
        )
        self._transformer.fit(data, discrete_columns)

        logger.info("Transforming training data...")
        encoded = self._transformer.transform(data)
        data_dim = self._transformer.output_dimensions

        logger.info("Setting up DataSampler...")
        self._data_sampler = DataSampler(
            encoded,
            self._transformer.column_infos,
            log_frequency=self.log_frequency,
            conditional_vector_type=self.cond_type,
            conditional_select_column_prob=self.cond_col_prob,
        )

        cond_dim = self._data_sampler.cond_dim
        self._train_gan(encoded, data_dim, cond_dim)

    def _train_gan(
        self,
        encoded_data: np.ndarray,
        data_dim: int,
        cond_dim: int,
    ) -> None:
        """Build networks and run the adversarial training loop."""
        gen_input_dim = self.embedding_dim + cond_dim

        self._generator = Generator(
            gen_input_dim, self.generator_dim, data_dim,
        ).to(self._device)

        self._discriminator = Discriminator(
            data_dim + cond_dim, self.discriminator_dim, self.pac,
        ).to(self._device)

        opt_g = optim.Adam(
            self._generator.parameters(),
            lr=self.generator_lr,
            betas=(0.5, 0.9),
            weight_decay=self.generator_decay,
        )
        opt_d = optim.Adam(
            self._discriminator.parameters(),
            lr=self.discriminator_lr,
            betas=(0.5, 0.9),
            weight_decay=self.discriminator_decay,
        )

        n_rows = encoded_data.shape[0]
        steps_per_epoch = max(1, n_rows // self.batch_size)
        activations = self._transformer.get_activation_functions()

        logger.info(
            "Training ACTGAN: %d epochs, batch_size=%d, data_dim=%d, cond_dim=%d, device=%s",
            self.epochs, self.batch_size, data_dim, cond_dim, self._device,
        )

        for epoch in range(self.epochs):
            epoch_loss_g = 0.0
            epoch_loss_d = 0.0
            epoch_loss_r = 0.0

            for step in range(steps_per_epoch):
                # ---- Discriminator update(s) ----
                for _ in range(self.discriminator_steps):
                    loss_d = self._discriminator_step(
                        encoded_data, opt_d, data_dim, cond_dim,
                    )
                    epoch_loss_d += loss_d

                # ---- Generator update ----
                loss_g, loss_r = self._generator_step(
                    encoded_data, opt_g, data_dim, cond_dim, activations,
                )
                epoch_loss_g += loss_g
                epoch_loss_r += loss_r

            avg_g = epoch_loss_g / steps_per_epoch
            avg_d = epoch_loss_d / (steps_per_epoch * self.discriminator_steps)
            avg_r = epoch_loss_r / steps_per_epoch

            if self.verbose or (epoch + 1) % 50 == 0 or epoch == 0:
                logger.info(
                    "Epoch %d/%d  loss_g=%.4f  loss_d=%.4f  loss_r=%.4f",
                    epoch + 1, self.epochs, avg_g, avg_d, avg_r,
                )

            if self.epoch_callback is not None:
                self.epoch_callback(EpochInfo(epoch, avg_g, avg_d, avg_r))

    # ------------------------------------------------------------------
    # Training steps
    # ------------------------------------------------------------------

    def _make_noise(self, batch_size: int, cond_dim: int) -> Tuple[torch.Tensor, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        noise = torch.randn(batch_size, self.embedding_dim, device=self._device)

        cond_result = self._data_sampler.sample_condvec(batch_size)
        if cond_result is None:
            return noise, None, None, None

        cond_vec, mask, col_ids, cat_ids = cond_result
        cond_t = torch.from_numpy(cond_vec).float().to(self._device)
        noise = torch.cat([noise, cond_t], dim=1)
        return noise, cond_vec, col_ids, cat_ids

    def _discriminator_step(
        self,
        data: np.ndarray,
        optimizer: optim.Adam,
        data_dim: int,
        cond_dim: int,
    ) -> float:
        noise, cond_vec, col_ids, cat_ids = self._make_noise(self.batch_size, cond_dim)

        # Real data
        if cond_vec is not None and col_ids is not None and cat_ids is not None:
            real_np = self._data_sampler.sample_data(self.batch_size, col_ids, cat_ids)
            cond_t = torch.from_numpy(cond_vec).float().to(self._device)
        else:
            idx = np.random.randint(len(data), size=self.batch_size)
            real_np = data[idx]
            cond_t = None

        real_t = torch.from_numpy(real_np).float().to(self._device)

        # Fake data
        fake = self._generator(noise)
        fake_act = self._apply_activations(fake, self._transformer.get_activation_functions())

        if cond_t is not None:
            real_cat = torch.cat([real_t, cond_t], dim=1)
            fake_cat = torch.cat([fake_act, cond_t], dim=1)
        else:
            real_cat = real_t
            fake_cat = fake_act

        y_real = self._discriminator(real_cat)
        y_fake = self._discriminator(fake_cat.detach())

        # WGAN loss + gradient penalty
        gp = self._discriminator.calc_gradient_penalty(
            real_cat, fake_cat.detach(), self._device,
        )
        loss = -(y_real.mean() - y_fake.mean()) + gp

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return loss.item()

    def _generator_step(
        self,
        data: np.ndarray,
        optimizer: optim.Adam,
        data_dim: int,
        cond_dim: int,
        activations: List[Tuple[int, str]],
    ) -> Tuple[float, float]:
        noise, cond_vec, col_ids, cat_ids = self._make_noise(self.batch_size, cond_dim)

        fake = self._generator(noise)
        fake_act = self._apply_activations(fake, activations)

        if cond_vec is not None:
            cond_t = torch.from_numpy(cond_vec).float().to(self._device)
            fake_cat = torch.cat([fake_act, cond_t], dim=1)
        else:
            fake_cat = fake_act

        y_fake = self._discriminator(fake_cat)
        loss_g = -y_fake.mean()

        # Reconstruction loss on conditional columns
        loss_r = torch.tensor(0.0, device=self._device)
        if cond_vec is not None:
            cond_t = torch.from_numpy(cond_vec).float().to(self._device)
            # Extract the discrete column outputs from the fake data
            # and compute cross-entropy with the conditional vector
            loss_r = self._reconstruction_loss(fake_act, cond_t)

        total = loss_g + self.reconstruction_loss_coef * loss_r

        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        return loss_g.item(), loss_r.item()

    def _reconstruction_loss(
        self,
        fake_act: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy between generated discrete columns and the condition."""
        loss = torch.tensor(0.0, device=self._device)
        infos = self._transformer.column_infos
        cond_offset = 0
        data_offset = 0

        for info in infos:
            dim = info.output_dimensions
            if info.column_type == ColumnType.DISCRETE:
                cond_block = cond_vec[:, cond_offset: cond_offset + dim]
                fake_block = fake_act[:, data_offset: data_offset + dim]
                # Cross-entropy
                loss += -(cond_block * torch.log(fake_block + 1e-8)).sum() / fake_block.size(0)
                cond_offset += dim
            data_offset += dim

        return loss

    # ------------------------------------------------------------------
    # Activation application
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_activations(
        data: torch.Tensor,
        activations: List[Tuple[int, str]],
    ) -> torch.Tensor:
        """Apply per-column activation functions to generator output."""
        parts: list[torch.Tensor] = []
        offset = 0
        for dim, act in activations:
            block = data[:, offset: offset + dim]
            if act == "tanh":
                parts.append(torch.tanh(block))
            elif act == "softmax":
                parts.append(torch.softmax(block, dim=1))
            elif act == "sigmoid":
                parts.append(torch.sigmoid(block))
            else:
                parts.append(block)
            offset += dim
        return torch.cat(parts, dim=1)

    # ------------------------------------------------------------------
    # Sample
    # ------------------------------------------------------------------

    def sample(self, n: int) -> pd.DataFrame:
        """Generate *n* synthetic rows.

        Args:
            n: Number of rows to generate.

        Returns:
            DataFrame with the same columns as the training data.
        """
        if self._generator is None or self._transformer is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        self._generator.eval()
        all_rows: list[np.ndarray] = []
        cond_dim = self._data_sampler.cond_dim if self._data_sampler else 0
        activations = self._transformer.get_activation_functions()

        remaining = n
        while remaining > 0:
            batch = min(remaining, self.batch_size)

            noise = torch.randn(batch, self.embedding_dim, device=self._device)
            if cond_dim > 0:
                # Uniform random conditions for sampling
                cond_result = self._data_sampler.sample_condvec(batch)
                if cond_result is not None:
                    cond_t = torch.from_numpy(cond_result[0]).float().to(self._device)
                    noise = torch.cat([noise, cond_t], dim=1)

            with torch.no_grad():
                fake = self._generator(noise)
                fake_act = self._apply_activations(fake, activations)

            all_rows.append(fake_act.cpu().numpy())
            remaining -= batch

        encoded = np.concatenate(all_rows, axis=0)[:n]
        self._generator.train()

        return self._transformer.inverse_transform(encoded)
