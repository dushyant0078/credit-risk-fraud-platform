"""Diagnostic charts for a single model's evaluation.

Same pattern as src/eda/plots.py: small, parametrized functions that
return one Plotly figure each, so the report assembler can call them
per model rather than hand-writing bespoke chart code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve as sk_calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "model") -> go.Figure:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig = px.imshow(
        cm,
        text_auto=True,
        x=["predicted negative", "predicted positive"],
        y=["actual negative", "actual positive"],
        color_continuous_scale="Blues",
        title=f"Confusion matrix — {model_name}",
    )
    return fig


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "model") -> go.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    fig = px.line(
        x=fpr, y=tpr, labels={"x": "false positive rate", "y": "true positive rate"},
        title=f"ROC curve — {model_name}",
    )
    fig.add_shape(type="line", line=dict(dash="dash", color="gray"), x0=0, y0=0, x1=1, y1=1)
    return fig


def plot_pr_curve(y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "model") -> go.Figure:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    fig = px.line(
        x=recall, y=precision, labels={"x": "recall", "y": "precision"},
        title=f"Precision-recall curve — {model_name}",
    )
    return fig


def plot_calibration_curve(
    y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "model", n_bins: int = 10
) -> go.Figure:
    frac_pos, mean_pred = sk_calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="quantile")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mean_pred, y=frac_pos, mode="lines+markers", name=model_name))
    fig.add_shape(type="line", line=dict(dash="dash", color="gray"), x0=0, y0=0, x1=1, y1=1)
    fig.update_layout(
        title=f"Calibration curve — {model_name}",
        xaxis_title="mean predicted probability",
        yaxis_title="fraction of positives",
    )
    return fig


def plot_lift_curve(
    y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "model", n_bins: int = 10
) -> go.Figure:
    df = pd.DataFrame({"y": y_true, "proba": y_proba}).sort_values("proba", ascending=False)
    df = df.reset_index(drop=True)
    df["bucket"] = pd.qcut(df.index, n_bins, labels=False, duplicates="drop")
    overall_rate = df["y"].mean()
    lift = df.groupby("bucket")["y"].mean() / max(overall_rate, 1e-9)
    fig = px.bar(
        x=[f"decile {i + 1}" for i in lift.index],
        y=lift.values,
        labels={"x": "score decile (highest-scored first)", "y": "lift over baseline rate"},
        title=f"Lift curve — {model_name}",
    )
    fig.add_hline(y=1.0, line_dash="dash", annotation_text="baseline")
    return fig


def plot_gain_curve(y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "model") -> go.Figure:
    df = pd.DataFrame({"y": y_true, "proba": y_proba}).sort_values("proba", ascending=False)
    df = df.reset_index(drop=True)
    df["cum_gain"] = df["y"].cumsum() / max(df["y"].sum(), 1)
    df["pct_population"] = (df.index + 1) / len(df)
    fig = px.line(
        df,
        x="pct_population",
        y="cum_gain",
        title=f"Cumulative gain curve — {model_name}",
        labels={"pct_population": "% of population contacted", "cum_gain": "% of positives captured"},
    )
    fig.add_shape(type="line", line=dict(dash="dash", color="gray"), x0=0, y0=0, x1=1, y1=1)
    return fig


def plot_cost_curve(cost_df: pd.DataFrame, optimal_threshold: float, model_name: str = "model") -> go.Figure:
    fig = px.line(
        cost_df, x="threshold", y="expected_cost", title=f"Expected cost by threshold — {model_name}"
    )
    fig.add_vline(
        x=optimal_threshold,
        line_dash="dash",
        annotation_text=f"cost-optimal = {optimal_threshold:.2f}",
    )
    return fig
