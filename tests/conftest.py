"""Shared pytest fixtures.

The dataframe fixtures wrap the shared synthetic-data generators in
src/utils/sample_data.py — the same generators used by the local demo
scripts — plus a couple of deliberately injected data-quality issues
(a duplicate row) so the cleaning tests have something to catch.
"""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.utils.sample_data import (
    make_synthetic_bureau_balance_df,
    make_synthetic_bureau_df,
    make_synthetic_credit_card_balance_df,
    make_synthetic_credit_df,
    make_synthetic_fraud_df,
    make_synthetic_installments_df,
    make_synthetic_pos_cash_df,
    make_synthetic_previous_application_df,
)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def synthetic_fraud_df() -> pd.DataFrame:
    df = make_synthetic_fraud_df(n=500, seed=42)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # inject one duplicate
    return df


@pytest.fixture()
def synthetic_credit_df() -> pd.DataFrame:
    return make_synthetic_credit_df(n=500, seed=7)


@pytest.fixture()
def synthetic_credit_aux_tables(synthetic_credit_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sk_ids = synthetic_credit_df["SK_ID_CURR"]
    bureau = make_synthetic_bureau_df(sk_ids)
    return {
        "bureau": bureau,
        "bureau_balance": make_synthetic_bureau_balance_df(bureau["SK_ID_BUREAU"]),
        "previous_application": make_synthetic_previous_application_df(sk_ids),
        "pos_cash": make_synthetic_pos_cash_df(sk_ids),
        "credit_card": make_synthetic_credit_card_balance_df(sk_ids),
        "installments": make_synthetic_installments_df(sk_ids),
    }
