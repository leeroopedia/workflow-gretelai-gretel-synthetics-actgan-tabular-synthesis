"""Data loading, metadata detection, and column transformation."""

from src.data.loader import load_data
from src.data.transformer import DataTransformer
from src.data.metadata import detect_metadata

__all__ = ["load_data", "DataTransformer", "detect_metadata"]
