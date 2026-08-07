"""Leakage-safe train/test splitting and post-split diagnostics."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def time_based_split(
    df: pd.DataFrame, time_column: str, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the most recent `test_size` fraction becomes test.

    Matches how the IEEE-CIS competition itself splits train/test (test
    transactions occur strictly after train transactions) — a random
    split here would give an optimistic estimate of real-world performance.
    """
    ordered = df.sort_values(time_column).reset_index(drop=True)
    split_idx = int(len(ordered) * (1 - test_size))
    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()
    return train_df, test_df


def stratified_split(
    df: pd.DataFrame, target_column: str, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified random split, preserving the target's class balance."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df[target_column], random_state=random_state
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def assert_no_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_column: str,
    time_column: str | None = None,
) -> None:
    """Fail loudly if the split violates basic leakage invariants.

    Checks:
    1. No shared IDs between train and test.
    2. If a time column is given, every train timestamp precedes every
       test timestamp (the split is truly chronological, not shuffled).
    """
    overlap = set(train_df[id_column]) & set(test_df[id_column])
    if overlap:
        raise ValueError(f"{len(overlap)} IDs appear in both train and test splits")

    if time_column is not None:
        if train_df[time_column].max() > test_df[time_column].min():
            raise ValueError(
                "Train split contains timestamps later than the earliest test "
                "timestamp — split is not chronological"
            )

    logger.info(
        "Leakage checks passed: %d train rows, %d test rows%s",
        len(train_df),
        len(test_df),
        ", chronological order verified" if time_column else "",
    )
