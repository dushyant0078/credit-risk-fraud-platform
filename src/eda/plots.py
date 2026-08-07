"""Reusable, parametrized Plotly chart builders.

Each function takes a dataframe and a column name (or a small set of
columns) and returns one `plotly.graph_objects.Figure`. The EDA report
(report.py) calls these once per relevant column to generate the
platform's full chart suite, rather than hand-writing one bespoke
chart per column — the same eight functions here produce 30+ figures
across the two datasets.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_missingness(df: pd.DataFrame, top_n: int = 25) -> go.Figure:
    """Horizontal bar chart of % missing per column, worst offenders first."""
    missing = df.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0].head(top_n)
    fig = px.bar(
        x=(missing.values * 100),
        y=missing.index,
        orientation="h",
        labels={"x": "% missing", "y": "column"},
        title="Missing values by column",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def plot_class_balance(df: pd.DataFrame, target: str) -> go.Figure:
    """Bar chart of target class counts — the imbalance visual."""
    counts = df[target].value_counts().sort_index()
    fig = px.bar(
        x=counts.index.astype(str),
        y=counts.values,
        labels={"x": target, "y": "count"},
        title=f"Class balance — {target}",
        text=counts.values,
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, numeric_columns: list[str]) -> go.Figure:
    """Correlation matrix heatmap over the given numeric columns."""
    cols = [c for c in numeric_columns if c in df.columns]
    corr = df[cols].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Correlation matrix (numeric features)",
    )
    return fig


def plot_numeric_distribution(df: pd.DataFrame, column: str, target: str | None = None) -> go.Figure:
    """Histogram of a numeric column, optionally overlaid by target class."""
    if target is not None and target in df.columns:
        fig = px.histogram(
            df,
            x=column,
            color=df[target].astype(str),
            barmode="overlay",
            opacity=0.6,
            nbins=40,
            title=f"Distribution of {column} by {target}",
        )
    else:
        fig = px.histogram(df, x=column, nbins=40, title=f"Distribution of {column}")
    return fig


def plot_numeric_by_target_box(df: pd.DataFrame, column: str, target: str) -> go.Figure:
    """Box plot of a numeric column split by target class."""
    fig = px.box(
        df,
        x=df[target].astype(str),
        y=column,
        title=f"{column} by {target}",
        labels={"x": target},
    )
    return fig


def plot_categorical_rate(df: pd.DataFrame, column: str, target: str, min_count: int = 5) -> go.Figure:
    """Bar chart of the target's positive rate within each category."""
    grouped = df.groupby(column, observed=True)[target].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= min_count].sort_values("mean", ascending=False)
    fig = px.bar(
        x=grouped.index.astype(str),
        y=grouped["mean"] * 100,
        labels={"x": column, "y": f"{target} rate (%)"},
        title=f"{target} rate by {column}",
        text=grouped["count"],
    )
    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
    return fig


def plot_time_trend(df: pd.DataFrame, time_column: str, target: str, bins: int = 30) -> go.Figure:
    """Line chart of the target's rate over time buckets."""
    bucketed = pd.cut(df[time_column], bins=bins)
    trend = df.groupby(bucketed, observed=True)[target].mean()
    fig = px.line(
        x=[str(interval) for interval in trend.index],
        y=trend.values * 100,
        labels={"x": time_column, "y": f"{target} rate (%)"},
        title=f"{target} rate over time",
    )
    fig.update_xaxes(tickangle=45)
    return fig
