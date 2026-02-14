#!/usr/bin/env python3
"""
End-to-end pipeline: train an ACTGAN model and generate synthetic data.

Combines the train and sample steps into a single invocation for convenience.

Usage:
    python scripts/run_pipeline.py --data data/train.csv --num-rows 1000 --output synthetic.csv
    python scripts/run_pipeline.py --data data/train.csv --config config/default.yaml --num-rows 500
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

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
    parser.add_argument("--data", required=True, help="Training data path (CSV or Parquet).")
    parser.add_argument("--config", default=None, help="YAML config file.")
    parser.add_argument("--discrete-columns", nargs="*", default=None, help="Discrete column names.")
    parser.add_argument("--num-rows", type=int, default=None, help="Rows to generate (default: from config).")
    parser.add_argument("--output", default="synthetic.csv", help="Output file path.")
    parser.add_argument("--model-path", default=None, help="Where to save the trained model.")
    parser.add_argument("--auto-transform-datetimes", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.num_rows is not None:
        cfg["num_rows"] = args.num_rows
    if args.model_path is not None:
        cfg["model_path"] = args.model_path
    if args.no_cuda:
        cfg["cuda"] = False
    if args.verbose:
        cfg["verbose"] = True
    if args.auto_transform_datetimes:
        cfg["auto_transform_datetimes"] = True

    # --- Step 1: Load data ---
    logger.info("Step 1/5: Loading data from %s", args.data)
    df, discrete_columns = load_data(args.data, args.discrete_columns)

    # --- Step 2: Metadata detection ---
    logger.info("Step 2/5: Detecting metadata...")
    df, empty_cols = detect_metadata(df, auto_transform_datetimes=cfg["auto_transform_datetimes"])

    # --- Step 3: Initialize and train ---
    cvt_str = cfg.get("conditional_vector_type", "SINGLE_DISCRETE")
    cond_vec_type = ConditionalVectorType(cvt_str)

    logger.info("Step 3/5: Training ACTGAN (%d epochs)...", cfg["epochs"])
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
    synthesizer.fit(df, discrete_columns)

    # --- Step 4: Generate synthetic data ---
    num_rows = cfg["num_rows"]
    logger.info("Step 4/5: Generating %d synthetic rows...", num_rows)
    synthetic_df = synthesizer.sample(num_rows)

    # --- Step 5: Save outputs ---
    logger.info("Step 5/5: Saving outputs...")
    save_model(synthesizer, cfg["model_path"])

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        synthetic_df.to_parquet(out, index=False)
    else:
        synthetic_df.to_csv(out, index=False)

    logger.info("Pipeline complete!")
    logger.info("  Model:     %s", cfg["model_path"])
    logger.info("  Synthetic: %s (%d rows)", out, len(synthetic_df))
    logger.info("  Columns:   %s", list(synthetic_df.columns))


if __name__ == "__main__":
    main()
