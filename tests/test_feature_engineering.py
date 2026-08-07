"""Tests for feature engineering (fraud + credit) and feature selection.

Credit-side tests exercise the full auxiliary-table aggregation using
the synthetic bureau/previous_application/POS/credit-card/installments
tables from conftest.py — the same code path that will run against the
real six-table join once the Kaggle data is downloaded.
"""

from __future__ import annotations

from src.feature_engineering.credit_features import build_credit_features
from src.feature_engineering.fraud_features import build_fraud_features
from src.feature_engineering.selection import (
    select_by_boruta,
    select_by_mutual_information,
    select_by_rfe,
)
from src.preprocessing.pipeline import build_credit_preprocessing, build_fraud_preprocessing


def test_fraud_features_add_expected_columns(synthetic_fraud_df):
    out = build_fraud_features(synthetic_fraud_df)
    for col in (
        "card1_txn_count_before",
        "card1_amt_rolling_mean",
        "card1_amt_rolling_std",
        "card1_seconds_since_last_txn",
        "card1_amt_vs_rolling_mean_ratio",
    ):
        assert col in out.columns


def test_fraud_rolling_features_exclude_current_row(synthetic_fraud_df):
    """A card's FIRST transaction must have no rolling/lag history —
    if it did, the feature would be leaking the current row into its
    own "history"."""
    out = build_fraud_features(synthetic_fraud_df)
    # card1_txn_count_before == 0 identifies each card's first transaction —
    # use that directly rather than groupby().first(), which silently skips
    # NaNs and would pick a LATER row instead of the literal first one.
    first_txns = out[out["card1_txn_count_before"] == 0]
    assert first_txns["card1_amt_rolling_mean"].isna().all()
    assert first_txns["card1_seconds_since_last_txn"].isna().all()


def test_fraud_features_row_count_unchanged(synthetic_fraud_df):
    out = build_fraud_features(synthetic_fraud_df)
    assert len(out) == len(synthetic_fraud_df)


def test_credit_features_ratio_columns_present(synthetic_credit_df):
    out = build_credit_features(synthetic_credit_df)
    assert "credit_income_ratio" in out.columns
    assert (out["credit_income_ratio"].dropna() > 0).all()


def test_credit_features_full_aggregation(synthetic_credit_df, synthetic_credit_aux_tables):
    out = build_credit_features(
        synthetic_credit_df,
        bureau_df=synthetic_credit_aux_tables["bureau"],
        bureau_balance_df=synthetic_credit_aux_tables["bureau_balance"],
        previous_application_df=synthetic_credit_aux_tables["previous_application"],
        pos_cash_df=synthetic_credit_aux_tables["pos_cash"],
        credit_card_df=synthetic_credit_aux_tables["credit_card"],
        installments_df=synthetic_credit_aux_tables["installments"],
    )
    # Row count must not change — aggregation, never a row-multiplying join.
    assert len(out) == len(synthetic_credit_df)

    for col in (
        "has_bureau_history",
        "has_previous_application_history",
        "has_pos_cash_history",
        "has_credit_card_history",
        "has_installments_history",
        "bureau_active_credit_count",
        "prev_approval_rate",
        "inst_is_late_mean",
    ):
        assert col in out.columns

    # Applicants with no bureau rows get flag=0, not a silently-merged row.
    has_history_ids = set(synthetic_credit_aux_tables["bureau"]["SK_ID_CURR"])
    no_history_rows = out[~out["SK_ID_CURR"].isin(has_history_ids)]
    if len(no_history_rows) > 0:
        assert no_history_rows["has_bureau_history"].eq(0).all()


def test_credit_features_missing_aux_tables_are_optional(synthetic_credit_df):
    # No aux tables passed at all — should still run, just without the
    # aggregated columns.
    out = build_credit_features(synthetic_credit_df)
    assert len(out) == len(synthetic_credit_df)
    assert "has_bureau_history" not in out.columns


def test_select_by_mutual_information_returns_subset(synthetic_credit_df):
    result = build_credit_preprocessing(synthetic_credit_df)
    selected = select_by_mutual_information(result.X_train, result.y_train, k=5)
    assert len(selected) == 5
    assert set(selected) <= set(result.X_train.select_dtypes(include=["number"]).columns)


def test_select_by_rfe_returns_subset(synthetic_credit_df):
    result = build_credit_preprocessing(synthetic_credit_df)
    selected = select_by_rfe(result.X_train, result.y_train, n_features_to_select=5)
    assert len(selected) == 5


def test_select_by_boruta_returns_subset_of_columns(synthetic_fraud_df):
    result = build_fraud_preprocessing(synthetic_fraud_df)
    numeric_cols = set(result.X_train.select_dtypes(include=["number"]).columns)
    # Small n_estimators/max_iter here purely to keep the test fast —
    # production feature selection would use the defaults.
    selected = select_by_boruta(result.X_train, result.y_train, n_estimators=30, max_iter=3)
    assert set(selected) <= numeric_cols
