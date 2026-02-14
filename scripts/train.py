#!/usr/bin/env python3
"""
Train an ACTGAN model on tabular data.

Usage:
    python scripts/train.py --data data/train.csv --config config/default.yaml
    python scripts/train.py --data data/train.csv --epochs 100 --batch-size 500
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_data
from src.data.metadata import detect_metadata
from src.persistence.model_io import save_model
from src.sampling.synthesizer import ACTGANSynthesizer
from src.utils.config import load_config
from src.utils.structures import ConditionalVectorType

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to training data (CSV or Parquet).",
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to YAML config file (default: built-in defaults).",
    )
    parser.add_argument(
        "--discrete-columns", nargs="*", default=None,
        help="Explicit list of discrete column names. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override training batch size.",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Override output model file path.",
    )
    parser.add_argument(
        "--auto-transform-datetimes", action="store_true",
        help="Auto-detect and convert datetime columns to Unix timestamps.",
    )
    parser.add_argument(
        "--no-cuda", action="store_true",
        help="Force CPU training (ignore CUDA even if available).",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # CLI overrides
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.model_path is not None:
        cfg["model_path"] = args.model_path
    if args.no_cuda:
        cfg["cuda"] = False
    if args.verbose:
        cfg["verbose"] = True
    if args.auto_transform_datetimes:
        cfg["auto_transform_datetimes"] = True

    logger.info("Loading data from %s", args.data)
    df, discrete_columns = load_data(args.data, args.discrete_columns)

    logger.info("Running metadata detection...")
    df, empty_cols = detect_metadata(df, auto_transform_datetimes=cfg["auto_transform_datetimes"])

    # Parse conditional vector type
    cvt_str = cfg.get("conditional_vector_type", "SINGLE_DISCRETE")
    cond_vec_type = ConditionalVectorType(cvt_str)

    logger.info("Initializing ACTGANSynthesizer...")
    synthesizer = ACTGANSynthesizer(
        embedding_dim=cfg["embedding_dim"],
        generator_dim=cfg["generator_dim"],
        discriminator_dim=cfg["discriminator_dim"],
        generator_lr=cfg["generator_lr"],
        generator_decay=cfg["generator_decay"],
        discriminator_lr=cfg["discriminator_lr"],
        discriminator_decay=cfg["discriminator_decay"],
        batch_size=cfg["batch_size"],
        discriminator_steps=cfg["discriminator_steps"],
        epochs=cfg["epochs"],
        pac=cfg["pac"],
        cuda=cfg["cuda"],
        log_frequency=cfg["log_frequency"],
        verbose=cfg["verbose"],
        binary_encoder_cutoff=cfg["binary_encoder_cutoff"],
        cbn_sample_size=cfg["cbn_sample_size"],
        conditional_vector_type=cond_vec_type,
        conditional_select_column_prob=cfg.get("conditional_select_column_prob"),
        reconstruction_loss_coef=cfg["reconstruction_loss_coef"],
    )

    logger.info("Starting training (%d epochs)...", cfg["epochs"])
    synthesizer.fit(df, discrete_columns)

    model_path = cfg["model_path"]
    save_model(synthesizer, model_path)
    logger.info("Training complete. Model saved to %s", model_path)


if __name__ == "__main__":
    main()
