"""
Shared data structures for the ACTGAN workflow.

Mirrors ``gretel_synthetics.actgan.structures``.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional


class ColumnType(Enum):
    """Whether a column is continuous or discrete."""

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"


class ConditionalVectorType(Enum):
    """Strategy for constructing conditional vectors during training.

    * ``SINGLE_DISCRETE`` -- classic CTGAN: condition on one discrete column.
    * ``ANYWAY`` -- ACTGAN extension: condition on multiple columns.
    """

    SINGLE_DISCRETE = "SINGLE_DISCRETE"
    ANYWAY = "ANYWAY"


@dataclass
class ColumnTransformInfo:
    """Metadata produced when a single column is fitted by :class:`DataTransformer`.

    Attributes:
        column_name: Original column name.
        column_type: Whether the column is continuous or discrete.
        transform: The fitted RDT transformer instance.
        encodings: List of :class:`ColumnEncoding` objects for this column.
    """

    column_name: str
    column_type: ColumnType
    transform: Any  # fitted RDT transformer
    encodings: list

    @property
    def output_dimensions(self) -> int:
        return sum(e.encoded_dim for e in self.encodings)


@dataclass
class ColumnIdInfo:
    """Mapping between a column condition and internal IDs."""

    discrete_column_id: int
    column_id: int
    value_id: int


@dataclass
class EpochInfo:
    """Per-epoch training metrics passed to the epoch callback.

    Attributes:
        epoch: Current epoch number (0-indexed).
        loss_g: Generator loss.
        loss_d: Discriminator loss.
        loss_r: Reconstruction loss on conditional columns.
    """

    epoch: int
    loss_g: float
    loss_d: float
    loss_r: float
