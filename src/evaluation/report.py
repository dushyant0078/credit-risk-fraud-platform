"""Assembles Milestone 7 evaluation output: a full point-metrics table
across every model (extending Milestone 6's AUC-only comparison), plus
a deep-dive diagnostic report for the single best model.

The deep dive is scoped to the best model deliberately, not all nine —
running ROC/PR/calibration/lift/gain/cost-curve analysis on every
candidate is not how this actually gets used in practice; you pick the
winner from the metrics table and study that one closely. Reuses
`render_html_report` from src/eda/report.py rather than duplicating
the HTML assembly logic — it was written generically enough (a figures
dict + an insights list + a title) to serve both milestones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eda.report import render_html_report
from src.evaluation.cost_matrix import CostMatrix, compute_expected_cost, cost_curve, find_optimal_threshold
from src.evaluation.metrics import compare_models_at_threshold, compute_metrics
from src.evaluation.plots import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_cost_curve,
    plot_gain_curve,
    plot_lift_curve,
    plot_pr_curve,
    plot_roc_curve,
)


def select_best_model(metrics_table: pd.DataFrame) -> str:
    """Best model by PR-AUC (see metrics.py docstring for why PR-AUC,
    not ROC-AUC, is the ranking metric at this class imbalance)."""
    return metrics_table.sort_values("pr_auc", ascending=False).iloc[0]["model"]


def build_deep_dive_report(
    model_name: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_matrix: CostMatrix,
    dataset_title: str,
) -> str:
    """Full diagnostic report (charts + insights) for one model."""
    default_metrics = compute_metrics(y_true, y_proba, threshold=0.5)
    optimal_threshold, optimal_cost = find_optimal_threshold(y_true, y_proba, cost_matrix)
    default_cost = compute_expected_cost(y_true, y_proba, 0.5, cost_matrix)
    optimal_metrics = compute_metrics(y_true, y_proba, threshold=optimal_threshold)
    y_pred_default = (y_proba >= 0.5).astype(int)

    figures = {
        "confusion_matrix_at_default_threshold": plot_confusion_matrix(
            y_true, y_pred_default, model_name
        ),
        "roc_curve": plot_roc_curve(y_true, y_proba, model_name),
        "precision_recall_curve": plot_pr_curve(y_true, y_proba, model_name),
        "calibration_curve": plot_calibration_curve(y_true, y_proba, model_name),
        "lift_curve": plot_lift_curve(y_true, y_proba, model_name),
        "cumulative_gain_curve": plot_gain_curve(y_true, y_proba, model_name),
        "expected_cost_by_threshold": plot_cost_curve(
            cost_curve(y_true, y_proba, cost_matrix), optimal_threshold, model_name
        ),
    }

    insights = [
        f"Best model by PR-AUC: <b>{model_name}</b> "
        f"(PR-AUC={default_metrics.pr_auc:.3f}, ROC-AUC={default_metrics.roc_auc:.3f}).",
        f"At the default 0.5 threshold: precision={default_metrics.precision:.1%}, "
        f"recall={default_metrics.recall:.1%}, F1={default_metrics.f1:.3f}, "
        f"catching {default_metrics.tp} of {default_metrics.tp + default_metrics.fn} positives, "
        f"with {default_metrics.fp} false positives.",
        f"Cost-optimal threshold: {optimal_threshold:.2f} (expected cost "
        f"{optimal_cost:,.0f} vs. {default_cost:,.0f} at the default 0.5) — at that threshold, "
        f"recall shifts to {optimal_metrics.recall:.1%} and precision to {optimal_metrics.precision:.1%}. "
        "Cost weights are illustrative (see cost_matrix.py) — replace with real unit economics "
        "before using this threshold operationally.",
    ]

    return render_html_report(
        figures, title=f"{dataset_title} — deep-dive evaluation: {model_name}", insights=insights
    )


def build_full_evaluation(
    model_probas: dict[str, np.ndarray],
    y_true: np.ndarray,
    cost_matrix: CostMatrix,
    dataset_title: str,
) -> tuple[pd.DataFrame, str, str]:
    """Full Milestone 7 output: metrics table for all models, the name
    of the best one, and its deep-dive HTML report."""
    metrics_table = compare_models_at_threshold(model_probas, y_true)
    best_model = select_best_model(metrics_table)
    deep_dive_html = build_deep_dive_report(
        best_model, y_true, model_probas[best_model], cost_matrix, dataset_title
    )
    return metrics_table, best_model, deep_dive_html
