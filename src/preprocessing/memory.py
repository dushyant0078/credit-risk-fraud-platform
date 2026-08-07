"""Memory optimization utilities."""

from __future__ import annotations

import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def optimize_dtypes(df: pd.DataFrame, category_threshold: float = 0.5) -> pd.DataFrame:
    """Downcast numeric columns and convert low-cardinality objects to category.

    Args:
        df: Input dataframe (not modified in place).
        category_threshold: Convert an object column to `category` dtype if
            its number of unique values is below this fraction of row count.

    Returns:
        A new dataframe with a reduced memory footprint.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    out = df.copy()

    for col in out.select_dtypes(include=["int64", "int32"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="integer")

    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="float")

    for col in out.select_dtypes(include=["object"]).columns:
        n_unique = out[col].nunique(dropna=True)
        if n_unique > 0 and n_unique / max(len(out), 1) < category_threshold:
            out[col] = out[col].astype("category")

    end_mem = out.memory_usage(deep=True).sum() / 1024**2
    reduction = 100 * (start_mem - end_mem) / start_mem if start_mem > 0 else 0.0
    logger.info(
        "Memory optimized: %.2f MB -> %.2f MB (-%.1f%%)", start_mem, end_mem, reduction
    )
    return out
