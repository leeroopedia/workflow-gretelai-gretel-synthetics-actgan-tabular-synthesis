"""
Metadata detection for tabular data.

Identifies datetime columns and empty (all-NaN) columns so they can be
handled correctly before fitting the DataTransformer. Mirrors the
gretel-synthetics ``detectors/sdv.py`` and ``detectors/dates.py`` logic.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def detect_datetime_columns(
    df: pd.DataFrame,
    sample_size: int = 1000,
) -> List[str]:
    """Return column names that look like datetimes.

    Heuristic: attempt ``pd.to_datetime`` on a sample of each object column.
    If more than 80 % of non-null values parse successfully, the column is
    considered a datetime.

    Args:
        df: Input DataFrame.
        sample_size: Number of rows to sample for detection.

    Returns:
        List of column names identified as datetimes.
    """
    datetime_cols: List[str] = []
    for col in df.select_dtypes(include=["object"]).columns:
        sample = df[col].dropna()
        if len(sample) == 0:
            continue
        sample = sample.head(sample_size)
        try:
            parsed = pd.to_datetime(sample, infer_datetime_format=True, errors="coerce")
            ratio = parsed.notna().sum() / len(sample)
            if ratio > 0.8:
                datetime_cols.append(col)
        except Exception:
            continue
    if datetime_cols:
        logger.info("Detected datetime columns: %s", datetime_cols)
    return datetime_cols


def detect_empty_columns(df: pd.DataFrame) -> List[str]:
    """Return column names where every value is NaN.

    Args:
        df: Input DataFrame.

    Returns:
        List of all-NaN column names.
    """
    empty = [col for col in df.columns if df[col].isna().all()]
    if empty:
        logger.info("Detected empty columns: %s", empty)
    return empty


def detect_metadata(
    df: pd.DataFrame,
    auto_transform_datetimes: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Run metadata detection and apply datetime conversions in-place.

    Args:
        df: Input DataFrame (modified in-place if datetimes are converted).
        auto_transform_datetimes: When ``True``, convert detected datetime
            columns to Unix timestamps (float seconds since epoch).

    Returns:
        Tuple of ``(modified_df, list_of_empty_column_names)``.
    """
    empty_cols = detect_empty_columns(df)
    for col in empty_cols:
        df[col] = 0.0
        logger.info("Filled empty column '%s' with 0.0", col)

    if auto_transform_datetimes:
        dt_cols = detect_datetime_columns(df)
        for col in dt_cols:
            df[col] = pd.to_datetime(df[col], errors="coerce").astype(np.int64) / 1e9
            logger.info("Converted datetime column '%s' to Unix timestamps", col)

    return df, empty_cols
