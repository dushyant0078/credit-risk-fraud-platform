"""Tests for the EDA chart builders and report assembly.

Uses the same synthetic data fixtures as the preprocessing tests, so
these run without a Kaggle download.
"""

from __future__ import annotations

import plotly.graph_objects as go

from src.eda.plots import (
    plot_categorical_rate,
    plot_class_balance,
    plot_correlation_heatmap,
    plot_missingness,
    plot_numeric_by_target_box,
    plot_numeric_distribution,
    plot_time_trend,
)
from src.eda.report import build_eda_report, build_fraud_figures, build_credit_figures


def test_plot_missingness_returns_figure_with_data(synthetic_fraud_df):
    fig = plot_missingness(synthetic_fraud_df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_plot_class_balance(synthetic_fraud_df):
    fig = plot_class_balance(synthetic_fraud_df, "isFraud")
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == 2  # two classes: 0 and 1


def test_plot_correlation_heatmap(synthetic_credit_df):
    fig = plot_correlation_heatmap(synthetic_credit_df, ["AMT_INCOME_TOTAL", "AMT_CREDIT"])
    assert isinstance(fig, go.Figure)


def test_plot_numeric_distribution_with_and_without_target(synthetic_fraud_df):
    fig_plain = plot_numeric_distribution(synthetic_fraud_df, "TransactionAmt")
    fig_split = plot_numeric_distribution(synthetic_fraud_df, "TransactionAmt", target="isFraud")
    assert isinstance(fig_plain, go.Figure)
    assert isinstance(fig_split, go.Figure)
    assert len(fig_split.data) == 2  # one trace per class


def test_plot_numeric_by_target_box(synthetic_credit_df):
    fig = plot_numeric_by_target_box(synthetic_credit_df, "AMT_INCOME_TOTAL", "TARGET")
    assert isinstance(fig, go.Figure)


def test_plot_categorical_rate(synthetic_fraud_df):
    fig = plot_categorical_rate(synthetic_fraud_df, "ProductCD", "isFraud")
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) <= synthetic_fraud_df["ProductCD"].nunique()


def test_plot_time_trend(synthetic_fraud_df):
    fig = plot_time_trend(synthetic_fraud_df, "TransactionDT", "isFraud")
    assert isinstance(fig, go.Figure)


def test_build_fraud_figures_produces_many_charts(synthetic_fraud_df):
    figures = build_fraud_figures(synthetic_fraud_df)
    assert len(figures) >= 15
    assert all(isinstance(fig, go.Figure) for fig in figures.values())


def test_build_credit_figures_produces_many_charts(synthetic_credit_df):
    figures = build_credit_figures(synthetic_credit_df)
    assert len(figures) >= 15
    assert all(isinstance(fig, go.Figure) for fig in figures.values())


def test_build_eda_report_html_is_well_formed(synthetic_fraud_df, synthetic_credit_df):
    fraud_html = build_eda_report(synthetic_fraud_df, dataset="fraud")
    credit_html = build_eda_report(synthetic_credit_df, dataset="credit")
    for html in (fraud_html, credit_html):
        assert "<html>" in html
        assert "plotly" in html.lower()
        assert "Business insights" in html
