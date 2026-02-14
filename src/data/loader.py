"""
Data loading utilities for ACTGAN workflow.

Supports CSV, Parquet, and in-memory DataFrames. Identifies discrete
(categorical / object / bool) vs. continuous (numeric) columns automatically.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)


def load_data(
    source: Union[str, pd.DataFrame],
    discrete_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load tabular data and identify discrete columns.

    Args:
        source: File path (CSV or Parquet) or an existing DataFrame.
        discrete_columns: Explicit list of discrete column names.  When
            ``None``, columns of type ``object``, ``category``, or ``bool``
            are treated as discrete.

    Returns:
        A tuple of ``(dataframe, discrete_column_names)``.

    Raises:
        FileNotFoundError: If *source* is a path that does not exist.
        ValueError: If the file extension is unsupported.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
        logger.info("Loaded DataFrame with %d rows and %d columns", len(df), len(df.columns))
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        if path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Use .csv or .parquet")
        logger.info("Loaded %s with %d rows and %d columns", path.name, len(df), len(df.columns))

    if discrete_columns is None:
        discrete_columns = [
            col for col in df.columns
            if df[col].dtype.kind in ("O", "b") or pd.api.types.is_categorical_dtype(df[col])
        ]
        logger.info("Auto-detected %d discrete columns: %s", len(discrete_columns), discrete_columns)
    else:
        missing = set(discrete_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Discrete columns not found in data: {missing}")

    return df, discrete_columns
