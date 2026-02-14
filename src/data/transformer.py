"""
Column-wise data transformer for ACTGAN.

Transforms raw tabular data into a normalized numeric representation suitable
for GAN training:

* **Continuous columns** are fitted with a Bayesian Gaussian Mixture Model
  (cluster-based normalization), producing a mode indicator and a normalized
  value per row.
* **Discrete columns** are one-hot or binary encoded depending on cardinality.

Mirrors ``gretel_synthetics.actgan.data_transformer.DataTransformer``.
"""

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture

from src.utils.encodings import (
    BinaryColumnEncoding,
    FloatColumnEncoding,
    OneHotColumnEncoding,
)
from src.utils.structures import ColumnTransformInfo, ColumnType

logger = logging.getLogger(__name__)


class DataTransformer:
    """Fit per-column transformations and convert data to / from encoded form.

    Args:
        max_clusters: Maximum Gaussian components for continuous columns.
        weight_threshold: Minimum mixture weight to keep a component.
        binary_encoder_cutoff: Cardinality above which binary encoding is used
            instead of one-hot.
        cbn_sample_size: If set, subsample rows when fitting the GMM.
        verbose: Enable debug logging.
    """

    def __init__(
        self,
        max_clusters: int = 10,
        weight_threshold: float = 0.005,
        binary_encoder_cutoff: int = 500,
        cbn_sample_size: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.max_clusters = max_clusters
        self.weight_threshold = weight_threshold
        self.binary_encoder_cutoff = binary_encoder_cutoff
        self.cbn_sample_size = cbn_sample_size
        self.verbose = verbose

        self._column_infos: List[ColumnTransformInfo] = []
        self._column_raw_dtypes: Dict[str, Any] = {}

    @property
    def column_infos(self) -> List[ColumnTransformInfo]:
        return list(self._column_infos)

    @property
    def output_dimensions(self) -> int:
        return sum(info.output_dimensions for info in self._column_infos)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        raw_data: pd.DataFrame,
        discrete_columns: Optional[Sequence[str]] = None,
    ) -> "DataTransformer":
        """Learn per-column transformations from *raw_data*.

        Args:
            raw_data: Training DataFrame.
            discrete_columns: Names of categorical columns.

        Returns:
            ``self`` for chaining.
        """
        discrete_columns = set(discrete_columns or [])
        self._column_infos = []
        self._column_raw_dtypes = {col: raw_data[col].dtype for col in raw_data.columns}

        for col in raw_data.columns:
            if col in discrete_columns:
                info = self._fit_discrete(raw_data, col)
            else:
                info = self._fit_continuous(raw_data, col)
            self._column_infos.append(info)
            if self.verbose:
                logger.debug(
                    "Fitted column '%s' (%s) -> %d dims",
                    col, info.column_type.value, info.output_dimensions,
                )

        logger.info(
            "DataTransformer fitted: %d columns -> %d output dimensions",
            len(self._column_infos), self.output_dimensions,
        )
        return self

    def _fit_continuous(self, data: pd.DataFrame, col: str) -> ColumnTransformInfo:
        """Fit a Bayesian GMM on a continuous column."""
        values = data[col].values.astype(float)
        values = values[~np.isnan(values)]

        if self.cbn_sample_size and len(values) > self.cbn_sample_size:
            rng = np.random.RandomState(42)
            values = rng.choice(values, size=self.cbn_sample_size, replace=False)

        gmm = BayesianGaussianMixture(
            n_components=self.max_clusters,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=0.001,
            n_init=1,
            random_state=42,
        )
        gmm.fit(values.reshape(-1, 1))

        # Keep only components above weight threshold
        valid_modes = gmm.weights_ > self.weight_threshold
        n_modes = max(valid_modes.sum(), 1)

        encodings = [
            FloatColumnEncoding(),                 # normalized value
            OneHotColumnEncoding(int(n_modes)),     # mode indicator
        ]
        return ColumnTransformInfo(
            column_name=col,
            column_type=ColumnType.CONTINUOUS,
            transform=gmm,
            encodings=encodings,
        )

    def _fit_discrete(self, data: pd.DataFrame, col: str) -> ColumnTransformInfo:
        """Fit an encoding on a discrete column."""
        n_unique = data[col].nunique(dropna=False)

        if n_unique > self.binary_encoder_cutoff:
            n_bits = max(1, math.ceil(math.log2(n_unique + 1)))
            encodings = [BinaryColumnEncoding(n_bits)]
        else:
            encodings = [OneHotColumnEncoding(n_unique)]

        return ColumnTransformInfo(
            column_name=col,
            column_type=ColumnType.DISCRETE,
            transform=None,  # categories are mapped by index
            encodings=encodings,
        )

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def transform(self, raw_data: pd.DataFrame) -> np.ndarray:
        """Convert *raw_data* to a 2-D encoded float array.

        Args:
            raw_data: DataFrame with the same columns used during ``fit``.

        Returns:
            Encoded numpy array of shape ``(n_rows, output_dimensions)``.
        """
        parts: List[np.ndarray] = []

        for info in self._column_infos:
            col_values = raw_data[info.column_name].values

            if info.column_type == ColumnType.CONTINUOUS:
                parts.append(self._transform_continuous(col_values, info))
            else:
                parts.append(self._transform_discrete(col_values, info))

        return np.concatenate(parts, axis=1).astype(np.float32)

    def _transform_continuous(
        self, values: np.ndarray, info: ColumnTransformInfo
    ) -> np.ndarray:
        gmm = info.transform
        values = values.astype(float).reshape(-1, 1)

        # Replace NaN with 0 for GMM prediction
        nan_mask = np.isnan(values.ravel())
        safe_values = np.where(nan_mask.reshape(-1, 1), 0.0, values)

        modes = gmm.predict(safe_values)
        means = gmm.means_.ravel()
        stds = np.sqrt(gmm.covariances_.ravel())

        # Normalize: (value - mode_mean) / (4 * mode_std)
        selected_means = means[modes]
        selected_stds = stds[modes]
        selected_stds = np.maximum(selected_stds, 1e-6)
        normalized = ((safe_values.ravel() - selected_means) / (4 * selected_stds)).reshape(-1, 1)

        # Mode indicator (one-hot)
        n_modes = info.encodings[1].encoded_dim
        mode_ohe = np.zeros((len(values), n_modes), dtype=np.float32)
        valid_modes = np.clip(modes, 0, n_modes - 1)
        mode_ohe[np.arange(len(values)), valid_modes] = 1.0

        return np.concatenate([normalized.astype(np.float32), mode_ohe], axis=1)

    def _transform_discrete(
        self, values: np.ndarray, info: ColumnTransformInfo
    ) -> np.ndarray:
        # Map categories to integer indices
        categories = sorted(set(values) - {np.nan, None})
        cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}

        indices = np.array([cat_to_idx.get(v, 0) for v in values], dtype=np.int64)
        return info.encodings[0].encode(indices)

    # ------------------------------------------------------------------
    # Inverse transform
    # ------------------------------------------------------------------

    def inverse_transform(self, data: np.ndarray) -> pd.DataFrame:
        """Convert an encoded array back to a DataFrame in the original space.

        Args:
            data: Encoded array of shape ``(n_rows, output_dimensions)``.

        Returns:
            Reconstructed DataFrame.
        """
        result: Dict[str, np.ndarray] = {}
        offset = 0

        for info in self._column_infos:
            dim = info.output_dimensions
            block = data[:, offset: offset + dim]
            offset += dim

            if info.column_type == ColumnType.CONTINUOUS:
                result[info.column_name] = self._inverse_continuous(block, info)
            else:
                result[info.column_name] = self._inverse_discrete(block, info)

        return pd.DataFrame(result)

    def _inverse_continuous(
        self, block: np.ndarray, info: ColumnTransformInfo
    ) -> np.ndarray:
        gmm = info.transform
        normalized = block[:, 0]
        n_modes = info.encodings[1].encoded_dim
        mode_ohe = block[:, 1: 1 + n_modes]

        modes = np.argmax(mode_ohe, axis=1)
        means = gmm.means_.ravel()
        stds = np.sqrt(gmm.covariances_.ravel())

        selected_means = means[np.clip(modes, 0, len(means) - 1)]
        selected_stds = stds[np.clip(modes, 0, len(stds) - 1)]
        selected_stds = np.maximum(selected_stds, 1e-6)

        return normalized * 4 * selected_stds + selected_means

    def _inverse_discrete(
        self, block: np.ndarray, info: ColumnTransformInfo
    ) -> np.ndarray:
        return info.encodings[0].decode(block)

    # ------------------------------------------------------------------
    # Activation info (used by synthesizer)
    # ------------------------------------------------------------------

    def get_activation_functions(self) -> List[Tuple[int, str]]:
        """Return ``(dim, activation)`` pairs for each column block.

        Used by the synthesizer to apply the correct final activation in
        the generator output layer.

        Returns:
            List of ``(output_dim, activation_name)`` tuples where
            activation_name is ``'tanh'`` for continuous value components,
            ``'softmax'`` for one-hot, and ``'sigmoid'`` for binary.
        """
        activations: List[Tuple[int, str]] = []
        for info in self._column_infos:
            if info.column_type == ColumnType.CONTINUOUS:
                # normalized value -> tanh
                activations.append((1, "tanh"))
                # mode indicator -> softmax
                activations.append((info.encodings[1].encoded_dim, "softmax"))
            else:
                enc = info.encodings[0]
                if isinstance(enc, OneHotColumnEncoding):
                    activations.append((enc.encoded_dim, "softmax"))
                else:
                    activations.append((enc.encoded_dim, "sigmoid"))
        return activations
