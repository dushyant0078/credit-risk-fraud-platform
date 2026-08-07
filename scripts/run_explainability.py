#!/usr/bin/env python
"""Produce the Milestone 8 explainability report: SHAP (global + local)
for the best tree-based model, LIME (local) for the actual Milestone 7
winner, business-interpretation bullets for both.

Uses real data from data/raw/ if present, otherwise schema-accurate
synthetic data.

Usage:
    python scripts/run_explainability.py --dataset fraud
    python scripts/run_explainability.py --dataset credit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explainability.report import (  # noqa: E402
    build_lime_section,
    build_shap_section,
    render_explainability_html,
)
from src.explainability.shap_utils import TREE_BASED_MODELS  # noqa: E402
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
    parser.add_argument("--shap-sample-size", type=int, default=150)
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
        dataset_title = "IEEE-CIS fraud detection"
    else:
        try:
            df = load_credit_data(raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_credit_df()
        result = build_credit_preprocessing(df)
        dataset_title = "Home Credit default risk"

    comparison, fitted = train_all(result.X_train, result.y_train, result.X_test, result.y_test)
    Xtr, Xte, ytr, yte = _to_numeric_arrays(result.X_train, result.X_test, result.y_train, result.y_test)
    feature_names = list(result.X_train.select_dtypes(include=["number"]).columns)

    # SHAP: best TREE-BASED model by test AUC (see shap_utils.py for why).
    tree_rows = comparison[comparison["model"].isin(TREE_BASED_MODELS)]
    shap_model_name = tree_rows.sort_values("test_auc", ascending=False).iloc[0]["model"]
    shap_trained = fitted[shap_model_name]
    sample_size = min(args.shap_sample_size, Xte.shape[0])
    shap_snippets, shap_insights = build_shap_section(
        shap_model_name, shap_trained.estimator, Xte[:sample_size], feature_names, instance_idx=0
    )

    # LIME: the actual Milestone 7 winner, whatever its type.
    lime_model_name = comparison.sort_values("test_auc", ascending=False).iloc[0]["model"]
    lime_trained = fitted[lime_model_name]
    lime_html, lime_insights = build_lime_section(
        lime_model_name, lime_trained.predict_proba, Xtr, Xte[0], feature_names
    )

    html = render_explainability_html(
        dataset_title,
        shap_model_name,
        shap_snippets,
        shap_insights,
        lime_model_name,
        lime_html,
        lime_insights,
    )
    out_path = output_dir / f"{args.dataset}_explainability_report.html"
    out_path.write_text(html, encoding="utf-8")
    logger.info("SHAP model: %s, LIME model: %s", shap_model_name, lime_model_name)
    logger.info("Explainability report written to %s", out_path)


if __name__ == "__main__":
    main()
