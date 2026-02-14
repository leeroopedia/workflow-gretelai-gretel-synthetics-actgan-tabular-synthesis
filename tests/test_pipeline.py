"""
Smoke tests for the ACTGAN tabular synthesis pipeline.

Validates that the end-to-end flow (fit → sample → save → load) runs
without errors on a small synthetic dataset.
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.loader import load_data
from src.data.metadata import detect_metadata
from src.data.transformer import DataTransformer
from src.persistence.model_io import load_model, save_model
from src.sampling.synthesizer import ACTGANSynthesizer
from src.utils.config import load_config


def _make_sample_df(n: int = 200) -> pd.DataFrame:
    """Create a small mixed-type DataFrame for testing."""
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "age": rng.randint(18, 80, size=n),
        "income": rng.normal(50000, 15000, size=n).round(2),
        "city": rng.choice(["New York", "London", "Tokyo", "Berlin"], size=n),
        "employed": rng.choice([True, False], size=n),
    })


class TestDataLoader:
    def test_load_dataframe(self):
        df = _make_sample_df()
        loaded_df, discrete = load_data(df)
        assert len(loaded_df) == 200
        assert "city" in discrete
        assert "employed" in discrete

    def test_load_csv(self, tmp_path):
        df = _make_sample_df()
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)
        loaded_df, discrete = load_data(str(csv_path))
        assert len(loaded_df) == 200


class TestDataTransformer:
    def test_fit_transform_roundtrip(self):
        df = _make_sample_df()
        dt = DataTransformer(max_clusters=3, binary_encoder_cutoff=10)
        dt.fit(df, discrete_columns=["city", "employed"])
        encoded = dt.transform(df)
        assert encoded.shape[0] == len(df)
        assert encoded.shape[1] == dt.output_dimensions
        reconstructed = dt.inverse_transform(encoded)
        assert list(reconstructed.columns) == list(df.columns)


class TestACTGANSynthesizer:
    def test_fit_and_sample(self):
        df = _make_sample_df()
        synth = ACTGANSynthesizer(
            embedding_dim=32,
            generator_dim=(32,),
            discriminator_dim=(32,),
            epochs=2,
            batch_size=100,
            pac=10,
            cuda=False,
        )
        synth.fit(df, discrete_columns=["city", "employed"])
        synthetic = synth.sample(50)
        assert len(synthetic) == 50
        assert list(synthetic.columns) == list(df.columns)


class TestPersistence:
    def test_save_load(self):
        df = _make_sample_df()
        synth = ACTGANSynthesizer(
            embedding_dim=32,
            generator_dim=(32,),
            discriminator_dim=(32,),
            epochs=2,
            batch_size=100,
            pac=10,
            cuda=False,
        )
        synth.fit(df, discrete_columns=["city", "employed"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name
        try:
            save_model(synth, path)
            loaded = load_model(path)
            result = loaded.sample(10)
            assert len(result) == 10
        finally:
            os.unlink(path)


class TestConfig:
    def test_defaults(self):
        cfg = load_config()
        assert cfg["epochs"] == 300
        assert cfg["batch_size"] == 500

    def test_yaml_override(self, tmp_path):
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text("epochs: 10\nbatch_size: 100\n")
        cfg = load_config(str(yaml_path))
        assert cfg["epochs"] == 10
        assert cfg["batch_size"] == 100
