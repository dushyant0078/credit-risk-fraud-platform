"""Data drift monitoring via Evidently.

Compares a reference dataset (typically the training set) against a
current dataset (a new batch of incoming data) and flags which numeric
columns have drifted, using a Kolmogorov-Smirnov test per column
(Evidently's default for numeric features). This is what would run on
a schedule in production, feeding the `/retrain` endpoint stubbed in
Milestone 2's API.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class DriftSummary:
    n_columns_checked: int
    n_columns_drifted: int
    drifted_columns: list[str]
    share_drifted: float


def run_drift_report(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, columns: list[str] | None = None
):
    """Run Evidently's DataDriftPreset over `columns` (numeric columns
    present in both frames by default) and return the raw report result —
    call `.save_html(path)` on it, or pass it to `summarize_drift`.
    """
    if columns is None:
        numeric_ref = set(reference_df.select_dtypes(include=["number"]).columns)
        numeric_cur = set(current_df.select_dtypes(include=["number"]).columns)
        columns = sorted(numeric_ref & numeric_cur)

    ref_ds = Dataset.from_pandas(reference_df[columns], data_definition=DataDefinition())
    cur_ds = Dataset.from_pandas(current_df[columns], data_definition=DataDefinition())

    report = Report(metrics=[DataDriftPreset()])
    return report.run(reference_data=ref_ds, current_data=cur_ds)


def summarize_drift(result, p_value_threshold: float = 0.05) -> DriftSummary:
    """Extract a plain DriftSummary from an Evidently report result —
    a column is flagged as drifted when its K-S test p-value falls
    below `p_value_threshold` (i.e. the null hypothesis that reference
    and current come from the same distribution is rejected)."""
    data = result.dict()
    drifted: list[str] = []
    n_checked = 0
    for metric in data["metrics"]:
        name = metric["metric_name"]
        if not name.startswith("ValueDrift(column="):
            continue
        column = name.split("column=", 1)[1].split(",")[0]
        n_checked += 1
        p_value = metric["value"]
        if isinstance(p_value, (int, float)) and p_value < p_value_threshold:
            drifted.append(column)

    share = len(drifted) / n_checked if n_checked else 0.0
    return DriftSummary(
        n_columns_checked=n_checked,
        n_columns_drifted=len(drifted),
        drifted_columns=drifted,
        share_drifted=share,
    )


def should_trigger_retrain(summary: DriftSummary, share_threshold: float = 0.3) -> bool:
    """Simple retraining trigger: more than `share_threshold` of checked
    columns have drifted. A real deployment would combine this with the
    performance-monitoring signal (falling live AUC/PR-AUC), not drift
    alone — data can drift without hurting the model, and the model can
    degrade without visible input drift."""
    triggered = summary.share_drifted > share_threshold
    if triggered:
        logger.warning(
            "Retrain trigger: %d/%d columns drifted (%.0f%%)",
            summary.n_columns_drifted,
            summary.n_columns_checked,
            summary.share_drifted * 100,
        )
    return triggered
