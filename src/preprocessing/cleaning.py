"""Duplicate removal, missing-value treatment, and outlier capping.

These operate generically over a dataframe plus explicit column-role
lists (numeric vs. categorical), so the same functions serve both the
fraud and credit-default datasets.
"""

from __future__ import annotations

import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def remove_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    """Drop exact duplicate rows (or duplicates on a subset of columns)."""
    before = len(df)
    out = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    dropped = before - len(out)
    if dropped:
        logger.info("Removed %d duplicate rows (subset=%s)", dropped, subset)
    return out


def treat_missing_values(
    df: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    add_missing_indicator: bool = True,
) -> pd.DataFrame:
    """Impute missing values and optionally flag where imputation happened.

    Numeric columns: median imputation.
    Categorical columns: a literal "missing" category — missingness
    itself is often predictive in both fraud and credit data (e.g. a
    missing employment history), so it's preserved as information
    rather than silently discarded.
    """
    out = df.copy()

    for col in numeric_columns:
        if col not in out.columns:
            continue
        missing_mask = out[col].isna()
        if missing_mask.any():
            if add_missing_indicator:
                out[f"{col}__was_missing"] = missing_mask.astype("int8")
            median = out[col].median()
            out[col] = out[col].fillna(median)

    for col in categorical_columns:
        if col not in out.columns:
            continue
        if out[col].isna().any():
            if isinstance(out[col].dtype, pd.CategoricalDtype) and (
                "missing" not in out[col].cat.categories
            ):
                out[col] = out[col].cat.add_categories(["missing"])
            out[col] = out[col].fillna("missing")

    return out


def cap_outliers_iqr(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> pd.DataFrame:
    """Cap numeric outliers to [Q1 - factor*IQR, Q3 + factor*IQR].

    Capping rather than row removal: dropping rows loses fraud/default
    signal disproportionately, since extreme values are often exactly
    where fraud and default risk concentrate.
    """
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        out[col] = out[col].clip(lower=lower, upper=upper)
    return out
