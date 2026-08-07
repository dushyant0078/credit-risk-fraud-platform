#!/usr/bin/env python
"""Train all nine models and produce the full Milestone 7 evaluation:
a metrics table across every model, plus a deep-dive diagnostic HTML
report for the best one by PR-AUC.

Uses real data from data/raw/ if present (run scripts/download_data.sh
first), otherwise falls back to schema-accurate synthetic data.

Usage:
    python scripts/run_evaluation.py --dataset fraud
    python scripts/run_evaluation.py --dataset credit --output-dir reports
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.cost_matrix import CREDIT_COST_MATRIX, FRAUD_COST_MATRIX  # noqa: E402
from src.evaluation.report import build_full_evaluation  # noqa: E402
from src.feature_engineering.fraud_features import build_fraud_features  # noqa: E402
from src.models.train import _to_numeric_arrays, train_all  # noqa: E402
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
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_fraud_df()
        df = build_fraud_features(df)
        result = build_fraud_preprocessing(df)
        cost_matrix = FRAUD_COST_MATRIX
        dataset_title = "IEEE-CIS fraud detection"
    else:
        try:
            df = load_credit_data(raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_credit_df()
        result = build_credit_preprocessing(df)
        cost_matrix = CREDIT_COST_MATRIX
        dataset_title = "Home Credit default risk"

    _comparison, fitted = train_all(result.X_train, result.y_train, result.X_test, result.y_test)

    _, Xte, _, yte = _to_numeric_arrays(result.X_train, result.X_test, result.y_train, result.y_test)
    # Go through TrainedModel.predict_proba(), not est.predict_proba() directly —
    # scale-sensitive models (logistic regression, neural network) need the
    # same StandardScaler transform here that they got during training.
    model_probas = {name: trained.predict_proba(Xte) for name, trained in fitted.items()}

    metrics_table, best_model, deep_dive_html = build_full_evaluation(
        model_probas, yte, cost_matrix, dataset_title
    )

    metrics_path = output_dir / f"{args.dataset}_full_metrics.csv"
    metrics_table.to_csv(metrics_path, index=False)

    report_path = output_dir / f"{args.dataset}_evaluation_report.html"
    report_path.write_text(deep_dive_html, encoding="utf-8")

    logger.info("Best model by PR-AUC: %s", best_model)
    logger.info("Metrics table written to %s", metrics_path)
    logger.info("Deep-dive report written to %s", report_path)
    print(metrics_table.to_string(index=False))


if __name__ == "__main__":
    main()
