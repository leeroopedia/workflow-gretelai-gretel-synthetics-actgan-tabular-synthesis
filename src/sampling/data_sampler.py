"""
Conditional-vector sampling for ACTGAN training and generation.

During training, the DataSampler creates conditional vectors that guide
the generator to produce rows matching a specific category distribution.
Two strategies are supported:

* **SINGLE_DISCRETE** (classic CTGAN): pick one random discrete column and
  one of its categories.
* **ANYWAY**: pick multiple columns with configurable probability.

Mirrors ``gretel_synthetics.actgan.data_sampler.DataSampler``.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

from src.utils.structures import ColumnTransformInfo, ColumnType, ConditionalVectorType

logger = logging.getLogger(__name__)


class DataSampler:
    """Build and sample conditional vectors from training data statistics.

    Args:
        data: Encoded training array (``n_rows x output_dim``).
        column_infos: Fitted column transform metadata.
        log_frequency: Use log-frequency weighting for category sampling.
        conditional_vector_type: Conditioning strategy.
        conditional_select_column_prob: Per-column selection probability
            for the ``ANYWAY`` strategy.
    """

    def __init__(
        self,
        data: np.ndarray,
        column_infos: List[ColumnTransformInfo],
        log_frequency: bool = True,
        conditional_vector_type: ConditionalVectorType = ConditionalVectorType.SINGLE_DISCRETE,
        conditional_select_column_prob: Optional[float] = None,
    ) -> None:
        self._data = data
        self._column_infos = column_infos
        self._log_frequency = log_frequency
        self._cond_type = conditional_vector_type
        self._select_col_prob = conditional_select_column_prob
        self._n_rows = data.shape[0]

        # Identify discrete columns and compute category probabilities
        self._discrete_infos: List[Tuple[int, ColumnTransformInfo, int]] = []
        offset = 0
        for info in column_infos:
            if info.column_type == ColumnType.DISCRETE:
                dim = info.output_dimensions
                self._discrete_infos.append((offset, info, dim))
            offset += info.output_dimensions

        self._category_probs: List[np.ndarray] = []
        self._row_indices_by_cat: List[List[np.ndarray]] = []

        for col_offset, info, dim in self._discrete_infos:
            block = data[:, col_offset: col_offset + dim]
            cat_ids = np.argmax(block, axis=1)

            # Per-category frequency
            freqs = np.zeros(dim, dtype=np.float64)
            row_idx_lists: List[np.ndarray] = []
            for cat in range(dim):
                mask = cat_ids == cat
                count = mask.sum()
                freqs[cat] = count
                row_idx_lists.append(np.where(mask)[0])

            if log_frequency:
                freqs = np.log1p(freqs)
            total = freqs.sum()
            probs = freqs / total if total > 0 else np.ones(dim) / dim

            self._category_probs.append(probs)
            self._row_indices_by_cat.append(row_idx_lists)

        self._cond_dim = sum(dim for _, _, dim in self._discrete_infos)
        logger.info(
            "DataSampler: %d discrete columns, cond_vec dim=%d",
            len(self._discrete_infos), self._cond_dim,
        )

    @property
    def cond_dim(self) -> int:
        """Dimension of the conditional vector."""
        return self._cond_dim

    def sample_condvec(self, batch_size: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Sample conditional vectors for SINGLE_DISCRETE mode.

        Args:
            batch_size: Number of conditional vectors to produce.

        Returns:
            ``None`` if there are no discrete columns.  Otherwise a tuple of:
            ``(cond_vec, mask, discrete_col_ids, category_ids_in_col)``.
        """
        if not self._discrete_infos:
            return None

        cond = np.zeros((batch_size, self._cond_dim), dtype=np.float32)
        mask = np.zeros((batch_size, self._cond_dim), dtype=np.float32)
        col_ids = np.zeros(batch_size, dtype=np.int64)
        cat_ids = np.zeros(batch_size, dtype=np.int64)

        for i in range(batch_size):
            # Pick a random discrete column
            disc_idx = np.random.randint(len(self._discrete_infos))
            probs = self._category_probs[disc_idx]
            cat = np.random.choice(len(probs), p=probs)

            # Build the conditional vector
            col_offset_in_cond = sum(
                d for _, _, d in self._discrete_infos[:disc_idx]
            )
            cond[i, col_offset_in_cond + cat] = 1.0
            dim = self._discrete_infos[disc_idx][2]
            mask[i, col_offset_in_cond: col_offset_in_cond + dim] = 1.0
            col_ids[i] = disc_idx
            cat_ids[i] = cat

        return cond, mask, col_ids, cat_ids

    def sample_data(self, n: int, col_idx: np.ndarray, cat_idx: np.ndarray) -> np.ndarray:
        """Sample training rows matching the given category conditions.

        Args:
            n: Number of rows to return.
            col_idx: Array of discrete column indices (one per sample).
            cat_idx: Array of category indices within the column.

        Returns:
            Training data array of shape ``(n, data_dim)``.
        """
        rows = np.zeros(n, dtype=np.int64)
        for i in range(n):
            row_candidates = self._row_indices_by_cat[col_idx[i]][cat_idx[i]]
            if len(row_candidates) == 0:
                rows[i] = np.random.randint(self._n_rows)
            else:
                rows[i] = np.random.choice(row_candidates)
        return self._data[rows]
