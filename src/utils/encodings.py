"""
Column encoding strategies for ACTGAN data transformation.

Provides three encoding types used by :class:`DataTransformer`:

* **FloatColumnEncoding** -- identity mapping for continuous values.
* **OneHotColumnEncoding** -- one-hot vectors for low-cardinality categoricals.
* **BinaryColumnEncoding** -- compact binary vectors for high-cardinality categoricals.

These mirror the implementations in ``gretel_synthetics.actgan.column_encodings``.
"""

from abc import ABC, abstractmethod

import numpy as np


class ColumnEncoding(ABC):
    """Base class for encoding / decoding a single transformed column."""

    @property
    @abstractmethod
    def encoded_dim(self) -> int:
        """Width of the encoded representation."""

    @abstractmethod
    def encode(self, decoded: np.ndarray) -> np.ndarray:
        """Convert a 1-D decoded array to a 2-D encoded matrix."""

    @abstractmethod
    def decode(self, encoded: np.ndarray) -> np.ndarray:
        """Convert a 2-D encoded matrix back to a 1-D decoded array."""


class FloatColumnEncoding(ColumnEncoding):
    """No-op encoding for continuous (float) columns."""

    @property
    def encoded_dim(self) -> int:
        return 1

    def encode(self, decoded: np.ndarray) -> np.ndarray:
        return decoded.reshape(-1, 1)

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        return encoded.ravel()


class OneHotColumnEncoding(ColumnEncoding):
    """One-hot encoding for discrete columns with few unique values.

    Args:
        num_values: Number of distinct category values.
    """

    def __init__(self, num_values: int) -> None:
        self._num_values = num_values

    @property
    def encoded_dim(self) -> int:
        return self._num_values

    def encode(self, decoded: np.ndarray) -> np.ndarray:
        out = np.zeros((len(decoded), self._num_values), dtype=np.float32)
        out[np.arange(len(decoded)), decoded.astype(int)] = 1.0
        return out

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        return np.argmax(encoded, axis=1)


class BinaryColumnEncoding(ColumnEncoding):
    """Binary encoding for discrete columns with many unique values.

    Args:
        num_bits: Number of bits required to represent all values.
    """

    def __init__(self, num_bits: int) -> None:
        self._num_bits = num_bits

    @property
    def encoded_dim(self) -> int:
        return self._num_bits

    def encode(self, decoded: np.ndarray) -> np.ndarray:
        values = decoded.astype(np.int64)
        out = np.zeros((len(values), self._num_bits), dtype=np.float32)
        for bit in range(self._num_bits):
            out[:, bit] = (values >> bit) & 1
        return out

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        bits = (encoded > 0.5).astype(np.int64)
        result = np.zeros(len(bits), dtype=np.int64)
        for bit in range(self._num_bits):
            result += bits[:, bit] << bit
        return result
