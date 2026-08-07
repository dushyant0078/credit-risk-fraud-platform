#!/usr/bin/env python
"""Generate an HTML EDA report for the fraud or credit dataset.

Uses the real downloaded data under data/raw/ if present (run
scripts/download_data.sh first), otherwise falls back to
schema-accurate synthetic data — so this can be reviewed before the
Kaggle download.

Usage:
    python scripts/run_eda.py --dataset fraud
    python scripts/run_eda.py --dataset credit --raw-dir data/raw --output-dir reports
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/run_eda.py` from the repo root without
# requiring `poetry install` or manually setting PYTHONPATH first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eda.report import build_eda_report  # noqa: E402
from src.preprocessing.loaders import load_credit_data, load_fraud_data  # noqa: E402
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
        out_path = output_dir / "fraud_eda_report.html"
    else:
        try:
            df = load_credit_data(raw_dir)
            logger.info("Using real Home Credit data from %s", raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_credit_df()
        out_path = output_dir / "credit_eda_report.html"

    html = build_eda_report(df, dataset=args.dataset)
    out_path.write_text(html, encoding="utf-8")
    logger.info("EDA report written to %s", out_path)


if __name__ == "__main__":
    main()
