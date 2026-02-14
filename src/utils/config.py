"""
Configuration loading and validation for ACTGAN workflow.

Reads YAML config files and provides a typed dictionary of parameters
with defaults matching the gretel-synthetics ACTGAN implementation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

# Defaults aligned with gretel-synthetics ACTGAN
DEFAULTS: Dict[str, Any] = {
    "embedding_dim": 128,
    "generator_dim": (256, 256),
    "discriminator_dim": (256, 256),
    "generator_lr": 2e-4,
    "generator_decay": 1e-6,
    "discriminator_lr": 2e-4,
    "discriminator_decay": 1e-6,
    "batch_size": 500,
    "discriminator_steps": 1,
    "pac": 10,
    "epochs": 300,
    "log_frequency": True,
    "verbose": False,
    "cuda": True,
    "binary_encoder_cutoff": 500,
    "binary_encoder_nan_handler": None,
    "cbn_sample_size": 250_000,
    "auto_transform_datetimes": False,
    "conditional_vector_type": "SINGLE_DISCRETE",
    "conditional_select_mean_columns": None,
    "conditional_select_column_prob": None,
    "reconstruction_loss_coef": 1.0,
    "force_conditioning": False,
    "learn_rounding_scheme": True,
    "enforce_min_max_values": True,
    "num_rows": 1000,
    "model_path": "models/actgan_model.pkl",
}


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, falling back to defaults.

    Args:
        path: Path to a YAML config file.  If ``None``, only defaults are used.

    Returns:
        Merged configuration dictionary.
    """
    config = dict(DEFAULTS)
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        with open(p) as f:
            user_cfg = yaml.safe_load(f) or {}
        config.update(user_cfg)
        logger.info("Loaded config from %s", p)

    # Coerce list dims to tuples
    for key in ("generator_dim", "discriminator_dim"):
        val = config[key]
        if isinstance(val, list):
            config[key] = tuple(val)

    return config
