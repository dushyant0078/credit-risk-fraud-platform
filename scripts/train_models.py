#!/usr/bin/env python
"""Train and compare all nine models for the fraud or credit dataset.

Uses real data from data/raw/ if present (run scripts/download_data.sh
first), otherwise falls back to schema-accurate synthetic data.

Usage:
    python scripts/train_models.py --dataset fraud
    python scripts/train_models.py --dataset credit --output-dir reports
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_engineering.fraud_features import build_fraud_features  # noqa: E402
from src.models.train import train_all  # noqa: E402
from src.preprocessing.loaders import load_credit_data, load_fraud_data  # noqa: E402
from src.preprocessing.pipeline import build_credit_preprocessing, build_fraud_preprocessing  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.sample_data import make_synthetic_credit_df, make_synthetic_fraud_df  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fraud", "credit"], required=True)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "fraud":
        try:
            df = load_fraud_data(raw_dir)
            logger.info("Using real IEEE-CIS data from %s", raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_fraud_df()
        df = build_fraud_features(df)
        result = build_fraud_preprocessing(df)
    else:
        try:
            df = load_credit_data(raw_dir)
            logger.info("Using real Home Credit data from %s", raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_credit_df()
        result = build_credit_preprocessing(df)

    comparison, _fitted = train_all(result.X_train, result.y_train, result.X_test, result.y_test)
    out_path = output_dir / f"{args.dataset}_model_comparison.csv"
    comparison.to_csv(out_path, index=False)
    logger.info("Model comparison written to %s", out_path)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
