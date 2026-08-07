"""Tests for the preprocessing pipeline.

Uses synthetic data shaped like the real IEEE-CIS and Home Credit
schemas (see conftest.py) — no Kaggle download required to run these.
"""

from __future__ import annotations

from src.preprocessing.cleaning import cap_outliers_iqr, remove_duplicates, treat_missing_values
from src.preprocessing.memory import optimize_dtypes
from src.preprocessing.pipeline import build_credit_preprocessing, build_fraud_preprocessing
from src.preprocessing.splitting import assert_no_leakage, time_based_split


def test_remove_duplicates_drops_injected_duplicate(synthetic_fraud_df):
    before = len(synthetic_fraud_df)
    out = remove_duplicates(synthetic_fraud_df, subset=["TransactionID"])
    assert len(out) == before - 1


def test_treat_missing_values_fills_and_flags(synthetic_fraud_df):
    out = treat_missing_values(
        synthetic_fraud_df, numeric_columns=["TransactionAmt"], categorical_columns=["card4"]
    )
    assert out["TransactionAmt"].isna().sum() == 0
    assert "TransactionAmt__was_missing" in out.columns
    assert out["card4"].isna().sum() == 0


def test_cap_outliers_bounds_extremes(synthetic_fraud_df):
    df = synthetic_fraud_df.copy()
    df.loc[0, "TransactionAmt"] = 1_000_000.0
    out = cap_outliers_iqr(df, ["TransactionAmt"])
    assert out["TransactionAmt"].max() < 1_000_000.0


def test_optimize_dtypes_does_not_increase_memory(synthetic_credit_df):
    before = synthetic_credit_df.memory_usage(deep=True).sum()
    out = optimize_dtypes(synthetic_credit_df)
    after = out.memory_usage(deep=True).sum()
    assert after <= before


def test_time_based_split_is_chronological_and_leak_free(synthetic_fraud_df):
    train_df, test_df = time_based_split(synthetic_fraud_df, "TransactionDT", test_size=0.2)
    assert train_df["TransactionDT"].max() <= test_df["TransactionDT"].min()
    assert_no_leakage(train_df, test_df, "TransactionID", "TransactionDT")


def test_fraud_pipeline_end_to_end(synthetic_fraud_df):
    result = build_fraud_preprocessing(synthetic_fraud_df)
    assert result.X_train.shape[0] == len(result.y_train)
    assert result.X_test.shape[0] == len(result.y_test)
    for suffix in ("_woe", "_freq", "_te"):
        assert f"ProductCD{suffix}" in result.X_train.columns
    assert result.X_train["ProductCD_woe"].isna().sum() == 0
    assert set(result.y_train.unique()) <= {0, 1}


def test_credit_pipeline_end_to_end(synthetic_credit_df):
    result = build_credit_preprocessing(synthetic_credit_df)
    assert result.X_train.shape[0] == len(result.y_train)
    assert set(result.y_train.unique()) <= {0, 1}
    assert "CODE_GENDER_woe" in result.X_train.columns
    assert result.X_train["AMT_INCOME_TOTAL__was_missing"].sum() > 0


def test_pipeline_output_never_contains_the_raw_target_column(synthetic_fraud_df, synthetic_credit_df):
    """Regression test: the target column must never appear in X_train/X_test —
    see the Milestone 5 fix in pipeline.py. A feature-selection or importance
    step given the raw label as a "feature" will rank it first every time."""
    fraud_result = build_fraud_preprocessing(synthetic_fraud_df)
    assert "isFraud" not in fraud_result.X_train.columns
    assert "isFraud" not in fraud_result.X_test.columns

    credit_result = build_credit_preprocessing(synthetic_credit_df)
    assert "TARGET" not in credit_result.X_train.columns
    assert "TARGET" not in credit_result.X_test.columns
