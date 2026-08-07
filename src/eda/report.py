"""Assembles the full EDA figure set and a business-insight narrative
for either dataset into one self-contained HTML report.

Which columns get charted is a deliberate curation, not "every column
we have": IEEE-CIS's 339 anonymized V-columns carry no interpretable
meaning individually, so charting all of them would be 339 uninspectable
plots rather than insight. The columns below are the ones with a real
business story (amount, product, device/network, demographic, external
score) — the same ones a risk or fraud analyst would ask about first.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.eda.plots import (
    plot_categorical_rate,
    plot_class_balance,
    plot_correlation_heatmap,
    plot_missingness,
    plot_numeric_by_target_box,
    plot_numeric_distribution,
    plot_time_trend,
)
from src.preprocessing.schema import (
    CREDIT_CORE_NUMERIC_COLUMNS,
    CREDIT_TARGET_COLUMN,
    FRAUD_TARGET_COLUMN,
    FRAUD_TIME_COLUMN,
)

FRAUD_EDA_NUMERIC_COLUMNS = ["TransactionAmt", "card1", "card2", "dist1", "C1", "C2", "D1", "D2"]
FRAUD_EDA_CATEGORICAL_COLUMNS = ["ProductCD", "card4", "card6", "P_emaildomain", "M1", "M2"]

CREDIT_EDA_NUMERIC_COLUMNS = CREDIT_CORE_NUMERIC_COLUMNS
CREDIT_EDA_CATEGORICAL_COLUMNS = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_FAMILY_STATUS",
    "FLAG_OWN_CAR",
    "OCCUPATION_TYPE",
]


def build_fraud_figures(df: pd.DataFrame) -> dict[str, go.Figure]:
    numeric_cols = [c for c in FRAUD_EDA_NUMERIC_COLUMNS if c in df.columns]
    categorical_cols = [c for c in FRAUD_EDA_CATEGORICAL_COLUMNS if c in df.columns]

    figures: dict[str, go.Figure] = {
        "missingness": plot_missingness(df),
        "class_balance": plot_class_balance(df, FRAUD_TARGET_COLUMN),
        "correlation": plot_correlation_heatmap(df, numeric_cols),
    }
    for col in numeric_cols:
        figures[f"distribution_{col}"] = plot_numeric_distribution(df, col, target=FRAUD_TARGET_COLUMN)
        figures[f"boxplot_{col}"] = plot_numeric_by_target_box(df, col, FRAUD_TARGET_COLUMN)
    for col in categorical_cols:
        figures[f"fraud_rate_by_{col}"] = plot_categorical_rate(df, col, FRAUD_TARGET_COLUMN)
    if FRAUD_TIME_COLUMN in df.columns:
        figures["fraud_rate_over_time"] = plot_time_trend(df, FRAUD_TIME_COLUMN, FRAUD_TARGET_COLUMN)
    return figures


def build_credit_figures(df: pd.DataFrame) -> dict[str, go.Figure]:
    numeric_cols = [c for c in CREDIT_EDA_NUMERIC_COLUMNS if c in df.columns]
    categorical_cols = [c for c in CREDIT_EDA_CATEGORICAL_COLUMNS if c in df.columns]

    figures: dict[str, go.Figure] = {
        "missingness": plot_missingness(df),
        "class_balance": plot_class_balance(df, CREDIT_TARGET_COLUMN),
        "correlation": plot_correlation_heatmap(df, numeric_cols),
    }
    for col in numeric_cols:
        figures[f"distribution_{col}"] = plot_numeric_distribution(df, col, target=CREDIT_TARGET_COLUMN)
        figures[f"boxplot_{col}"] = plot_numeric_by_target_box(df, col, CREDIT_TARGET_COLUMN)
    for col in categorical_cols:
        figures[f"default_rate_by_{col}"] = plot_categorical_rate(df, col, CREDIT_TARGET_COLUMN)
    return figures


def fraud_business_insights(df: pd.DataFrame) -> list[str]:
    insights = []
    if FRAUD_TARGET_COLUMN in df.columns:
        rate = df[FRAUD_TARGET_COLUMN].mean()
        insights.append(
            f"Fraud rate in this sample: {rate:.2%} — roughly a {(1 - rate) / max(rate, 1e-9):.0f}:1 "
            "class imbalance, which is why threshold tuning and cost-sensitive "
            "evaluation matter more here than raw accuracy."
        )
        if "TransactionAmt" in df.columns:
            fraud_amt = df.loc[df[FRAUD_TARGET_COLUMN] == 1, "TransactionAmt"].median()
            legit_amt = df.loc[df[FRAUD_TARGET_COLUMN] == 0, "TransactionAmt"].median()
            insights.append(
                f"Median transaction amount: ${fraud_amt:.2f} for fraud vs. ${legit_amt:.2f} "
                "for legitimate transactions."
            )
    insights.append(
        "TransactionDT is relative time, not a timestamp — the time-trend chart and "
        "the train/test split both respect chronological order to avoid leakage."
    )
    return insights


def credit_business_insights(df: pd.DataFrame) -> list[str]:
    insights = []
    if CREDIT_TARGET_COLUMN in df.columns:
        rate = df[CREDIT_TARGET_COLUMN].mean()
        insights.append(f"Default rate in this sample: {rate:.2%}.")
        if "AMT_INCOME_TOTAL" in df.columns:
            default_income = df.loc[df[CREDIT_TARGET_COLUMN] == 1, "AMT_INCOME_TOTAL"].median()
            repaid_income = df.loc[df[CREDIT_TARGET_COLUMN] == 0, "AMT_INCOME_TOTAL"].median()
            insights.append(
                f"Median income: {default_income:,.0f} for defaulters vs. "
                f"{repaid_income:,.0f} for non-defaulters."
            )
    insights.append(
        "DAYS_BIRTH and DAYS_EMPLOYED are negative day-counts relative to the "
        "application date — sign and units matter when engineering age/tenure "
        "features from them in Milestone 5."
    )
    return insights


def render_html_report(figures: dict[str, go.Figure], title: str, insights: list[str]) -> str:
    """Combine multiple Plotly figures plus narrative bullets into one HTML page."""
    parts = [
        "<html><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "<style>body{font-family:-apple-system,sans-serif;max-width:1000px;"
        "margin:40px auto;padding:0 20px;color:#222;}"
        "h1{font-size:22px;} h2{font-size:15px;margin-top:36px;color:#444;}"
        "li{margin-bottom:6px;}</style>",
        "</head><body>",
        f"<h1>{title}</h1>",
        "<h2>Business insights</h2><ul>",
    ]
    parts += [f"<li>{insight}</li>" for insight in insights]
    parts.append("</ul>")

    first = True
    for name, fig in figures.items():
        parts.append(f"<h2>{name.replace('_', ' ')}</h2>")
        parts.append(pio.to_html(fig, full_html=False, include_plotlyjs="cdn" if first else False))
        first = False

    parts.append("</body></html>")
    return "\n".join(parts)


def build_eda_report(df: pd.DataFrame, dataset: str) -> str:
    """Build the complete HTML EDA report string for `dataset` ('fraud' or 'credit')."""
    if dataset == "fraud":
        figures = build_fraud_figures(df)
        insights = fraud_business_insights(df)
        title = "IEEE-CIS fraud detection — exploratory data analysis"
    elif dataset == "credit":
        figures = build_credit_figures(df)
        insights = credit_business_insights(df)
        title = "Home Credit default risk — exploratory data analysis"
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}, expected 'fraud' or 'credit'")
    return render_html_report(figures, title, insights)
