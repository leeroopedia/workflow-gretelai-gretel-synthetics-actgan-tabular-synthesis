#!/usr/bin/env python3
"""
Generate synthetic rows from a trained ACTGAN model.

Usage:
    python scripts/sample.py --model models/actgan_model.pkl --num-rows 1000 --output synthetic.csv
    python scripts/sample.py --model models/actgan_model.pkl --num-rows 500 --output synthetic.parquet
    python scripts/sample.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.persistence.model_io import load_model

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
        "--model", required=True,
        help="Path to a saved ACTGAN model (.pkl).",
    )
    parser.add_argument(
        "--num-rows", type=int, default=1000,
        help="Number of synthetic rows to generate (default: 1000).",
    )
    parser.add_argument(
        "--output", default="synthetic.csv",
        help="Output file path (.csv or .parquet). Default: synthetic.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading model from %s", args.model)
    synthesizer = load_model(args.model)

    logger.info("Generating %d synthetic rows...", args.num_rows)
    synthetic_df = synthesizer.sample(args.num_rows)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.suffix == ".parquet":
        synthetic_df.to_parquet(out, index=False)
    else:
        synthetic_df.to_csv(out, index=False)

    logger.info("Saved %d rows to %s", len(synthetic_df), out)
    logger.info("Columns: %s", list(synthetic_df.columns))
    logger.info("Preview:\n%s", synthetic_df.head())


if __name__ == "__main__":
    main()
