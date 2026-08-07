"""Transaction-frequency, rolling-statistic, lag, and ratio features
for the fraud dataset.

Every function that derives a per-card statistic uses only PRIOR
transactions relative to the current row (via `.shift(1)` after
sorting by `TransactionDT`) — including the current row's own amount
in, say, a "card average amount" feature would leak label-correlated
signal indirectly, since fraud amounts skew whatever average includes
them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.schema import FRAUD_TIME_COLUMN


def add_frequency_features(df: pd.DataFrame, group_col: str = "card1") -> pd.DataFrame:
    """Running count of PRIOR transactions by the same card (excludes the
    current transaction — the first transaction for any card gets 0).
    """
    out = df.sort_values(FRAUD_TIME_COLUMN).copy()
    out[f"{group_col}_txn_count_before"] = out.groupby(group_col).cumcount()
    return out.sort_index()


def add_rolling_amount_stats(
    df: pd.DataFrame, group_col: str = "card1", window: int = 5
) -> pd.DataFrame:
    """Rolling mean/std of TransactionAmt over the last `window` PRIOR
    transactions for the same card. The current row's own amount is
    excluded via `shift(1)` before the rolling window is applied, so
    the first transaction for any card is NaN by construction — that's
    the leakage guarantee, not a bug.
    """
    out = df.sort_values(FRAUD_TIME_COLUMN).copy()
    shifted = out.groupby(group_col)["TransactionAmt"].shift(1)
    grouped_shifted = shifted.groupby(out[group_col])
    out[f"{group_col}_amt_rolling_mean"] = grouped_shifted.transform(
        lambda s: s.rolling(window, min_periods=1).mean()
    )
    out[f"{group_col}_amt_rolling_std"] = grouped_shifted.transform(
        lambda s: s.rolling(window, min_periods=1).std()
    )
    return out.sort_index()


def add_lag_features(df: pd.DataFrame, group_col: str = "card1") -> pd.DataFrame:
    """Seconds since the same card's previous transaction (NaN for a
    card's first transaction).
    """
    out = df.sort_values(FRAUD_TIME_COLUMN).copy()
    out[f"{group_col}_seconds_since_last_txn"] = out[FRAUD_TIME_COLUMN] - out.groupby(group_col)[
        FRAUD_TIME_COLUMN
    ].shift(1)
    return out.sort_index()


def add_ratio_features(df: pd.DataFrame, group_col: str = "card1") -> pd.DataFrame:
    """Ratio of the current amount to that card's PRIOR rolling average.

    Requires `add_rolling_amount_stats` to have run first — a large
    ratio (this transaction is much bigger than the card's recent
    pattern) is one of the more directly interpretable fraud signals.
    """
    out = df.copy()
    mean_col = f"{group_col}_amt_rolling_mean"
    if mean_col in out.columns and "TransactionAmt" in out.columns:
        out[f"{group_col}_amt_vs_rolling_mean_ratio"] = out["TransactionAmt"] / out[mean_col].replace(
            0, np.nan
        )
    if {"C1", "C2"} <= set(out.columns):
        out["c1_c2_ratio"] = out["C1"] / out["C2"].replace(0, np.nan)
    return out


def build_fraud_features(df: pd.DataFrame, group_col: str = "card1") -> pd.DataFrame:
    """Full feature-engineering pipeline for the fraud dataset."""
    out = add_frequency_features(df, group_col=group_col)
    out = add_rolling_amount_stats(out, group_col=group_col)
    out = add_lag_features(out, group_col=group_col)
    out = add_ratio_features(out, group_col=group_col)
    return out
