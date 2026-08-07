"""Tests for Milestone 7: metrics, cost-matrix threshold optimization,
diagnostic plots, and report assembly.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from src.evaluation.cost_matrix import CostMatrix, compute_expected_cost, find_optimal_threshold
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
from src.evaluation.report import build_deep_dive_report, build_full_evaluation, select_best_model


@pytest.fixture()
def known_case():
    # 10 examples, hand-picked so the confusion matrix at threshold=0.5
    # is exactly known: TP=3, FN=1, FP=2, TN=4.
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_proba = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.55, 0.2, 0.1, 0.05, 0.4])
    return y_true, y_proba


def test_compute_metrics_matches_hand_computed_confusion_matrix(known_case):
    y_true, y_proba = known_case
    m = compute_metrics(y_true, y_proba, threshold=0.5)
    assert (m.tp, m.fn, m.fp, m.tn) == (3, 1, 2, 4)
    assert m.precision == pytest.approx(3 / 5)
    assert m.recall == pytest.approx(3 / 4)


def test_compare_models_at_threshold_ranks_by_pr_auc(known_case):
    y_true, y_proba = known_case
    worse_proba = np.random.default_rng(0).uniform(0, 1, size=len(y_true))
    table = compare_models_at_threshold({"good": y_proba, "random": worse_proba}, y_true)
    assert table.iloc[0]["model"] == "good"
    assert list(table.columns[:2]) == ["model", "threshold"]


def test_cost_optimal_threshold_beats_or_matches_default(known_case):
    y_true, y_proba = known_case
    cost_matrix = CostMatrix(cost_fp=1.0, cost_fn=10.0)
    optimal_threshold, optimal_cost = find_optimal_threshold(y_true, y_proba, cost_matrix)
    default_cost = compute_expected_cost(y_true, y_proba, 0.5, cost_matrix)
    assert 0.0 < optimal_threshold < 1.0
    assert optimal_cost <= default_cost


def test_high_fn_cost_pushes_optimal_threshold_down(known_case):
    """A steeper false-negative cost should never push the optimal
    threshold UP — catching more positives means a lower bar."""
    y_true, y_proba = known_case
    low_fn_cost = CostMatrix(cost_fp=1.0, cost_fn=1.0)
    high_fn_cost = CostMatrix(cost_fp=1.0, cost_fn=20.0)
    t_low, _ = find_optimal_threshold(y_true, y_proba, low_fn_cost)
    t_high, _ = find_optimal_threshold(y_true, y_proba, high_fn_cost)
    assert t_high <= t_low


def test_all_plot_functions_return_figures(known_case):
    y_true, y_proba = known_case
    y_pred = (y_proba >= 0.5).astype(int)
    from src.evaluation.cost_matrix import cost_curve

    figs = [
        plot_confusion_matrix(y_true, y_pred),
        plot_roc_curve(y_true, y_proba),
        plot_pr_curve(y_true, y_proba),
        plot_calibration_curve(y_true, y_proba, n_bins=3),
        plot_lift_curve(y_true, y_proba, n_bins=2),
        plot_gain_curve(y_true, y_proba),
        plot_cost_curve(cost_curve(y_true, y_proba, CostMatrix()), optimal_threshold=0.4),
    ]
    assert all(isinstance(f, go.Figure) for f in figs)


def test_select_best_model_picks_highest_pr_auc(known_case):
    y_true, y_proba = known_case
    rng = np.random.default_rng(1)
    worse_proba = rng.uniform(0, 1, size=len(y_true))
    table = compare_models_at_threshold({"good": y_proba, "random": worse_proba}, y_true)
    assert select_best_model(table) == "good"


def test_build_deep_dive_report_is_well_formed_html(known_case):
    y_true, y_proba = known_case
    html = build_deep_dive_report("test_model", y_true, y_proba, CostMatrix(), "Test dataset")
    assert "<html>" in html
    assert "test_model" in html
    assert "cost-optimal" in html.lower() or "cost-optimal threshold".lower() in html.lower()


def test_build_full_evaluation_end_to_end(known_case):
    y_true, y_proba = known_case
    rng = np.random.default_rng(2)
    worse_proba = rng.uniform(0, 1, size=len(y_true))
    metrics_table, best_model, html = build_full_evaluation(
        {"good": y_proba, "random": worse_proba}, y_true, CostMatrix(), "Test dataset"
    )
    assert best_model == "good"
    assert len(metrics_table) == 2
    assert "<html>" in html
