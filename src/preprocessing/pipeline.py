"""End-to-end preprocessing orchestration for both problems.

Each `build_*_preprocessing` function takes a raw dataframe and returns
the cleaned, split, and encoded train/test data plus the fitted
encoders — all encoders are fit strictly on the training split.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.preprocessing.cleaning import cap_outliers_iqr, remove_duplicates, treat_missing_values
from src.preprocessing.encoding import FrequencyEncoder, KFoldTargetEncoder, WOEEncoder
from src.preprocessing.schema import (
    CREDIT_CATEGORICAL_COLUMNS,
    CREDIT_CORE_NUMERIC_COLUMNS,
    CREDIT_ID_COLUMN,
    CREDIT_TARGET_COLUMN,
    FRAUD_CATEGORICAL_COLUMNS,
    FRAUD_ID_COLUMN,
    FRAUD_NUMERIC_COLUMNS,
    FRAUD_TARGET_COLUMN,
    FRAUD_TIME_COLUMN,
)
from src.preprocessing.splitting import assert_no_leakage, stratified_split, time_based_split
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class PreprocessedData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    woe_encoder: WOEEncoder
    freq_encoder: FrequencyEncoder
    target_encoder: KFoldTargetEncoder


def build_fraud_preprocessing(df: pd.DataFrame, test_size: float = 0.2) -> PreprocessedData:
    """Full preprocessing pipeline for the IEEE-CIS fraud dataset."""
    df = remove_duplicates(df, subset=[FRAUD_ID_COLUMN])

    present_categorical = [c for c in FRAUD_CATEGORICAL_COLUMNS if c in df.columns]
    present_numeric = [c for c in FRAUD_NUMERIC_COLUMNS if c in df.columns]

    df = treat_missing_values(df, present_numeric, present_categorical)
    if "TransactionAmt" in df.columns:
        df = cap_outliers_iqr(df, ["TransactionAmt"])

    train_df, test_df = time_based_split(df, FRAUD_TIME_COLUMN, test_size=test_size)
    assert_no_leakage(train_df, test_df, FRAUD_ID_COLUMN, FRAUD_TIME_COLUMN)

    return _encode_and_package(train_df, test_df, present_categorical, FRAUD_TARGET_COLUMN)


def build_credit_preprocessing(df: pd.DataFrame, test_size: float = 0.2) -> PreprocessedData:
    """Full preprocessing pipeline for the Home Credit default-risk dataset."""
    df = remove_duplicates(df, subset=[CREDIT_ID_COLUMN])

    present_categorical = [c for c in CREDIT_CATEGORICAL_COLUMNS if c in df.columns]
    present_numeric = [c for c in CREDIT_CORE_NUMERIC_COLUMNS if c in df.columns]

    df = treat_missing_values(df, present_numeric, present_categorical)
    df = cap_outliers_iqr(df, present_numeric)

    train_df, test_df = stratified_split(df, CREDIT_TARGET_COLUMN, test_size=test_size)
    assert_no_leakage(train_df, test_df, CREDIT_ID_COLUMN)

    return _encode_and_package(train_df, test_df, present_categorical, CREDIT_TARGET_COLUMN)


def _encode_and_package(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_columns: list[str],
    target_column: str,
) -> PreprocessedData:
    y_train = train_df[target_column]
    y_test = test_df[target_column]

    woe = WOEEncoder(columns=categorical_columns).fit(train_df, y_train)
    freq = FrequencyEncoder(columns=categorical_columns).fit(train_df)
    target_enc = KFoldTargetEncoder(columns=categorical_columns).fit(train_df, y_train)

    X_train = woe.transform(train_df)
    X_train = freq.transform(X_train)
    X_train = target_enc.transform_train(X_train, y_train)

    X_test = woe.transform(test_df)
    X_test = freq.transform(X_test)
    X_test = target_enc.transform(X_test)

    # The encoders only ADD columns — the raw target column is still sitting
    # in the frame at this point. Drop it explicitly rather than relying on
    # every downstream caller to remember to exclude it: leaving it in is
    # exactly how a feature-selection or importance step ends up "learning"
    # that the label perfectly predicts itself.
    X_train = X_train.drop(columns=[target_column])
    X_test = X_test.drop(columns=[target_column])

    logger.info(
        "Preprocessing complete: train=%s test=%s, positive rate train=%.4f test=%.4f",
        X_train.shape,
        X_test.shape,
        y_train.mean(),
        y_test.mean(),
    )

    return PreprocessedData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        woe_encoder=woe,
        freq_encoder=freq,
        target_encoder=target_enc,
    )
