"""Data dictionary and column-group definitions for both datasets.

Hand-authored from the public Kaggle documentation for IEEE-CIS Fraud
Detection and Home Credit Default Risk. These drive dtype optimization,
categorical/numeric routing in encoding, and the join keys used in
loaders.py — this module is the single source of truth for "what kind
of column is this", so it doesn't drift between preprocessing steps.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# IEEE-CIS Fraud Detection
# ---------------------------------------------------------------------------

FRAUD_ID_COLUMN = "TransactionID"
FRAUD_TIME_COLUMN = "TransactionDT"
FRAUD_TARGET_COLUMN = "isFraud"

# Vesta-engineered anonymized numeric feature block.
FRAUD_V_COLUMNS = [f"V{i}" for i in range(1, 340)]
# Counting features (numeric).
FRAUD_C_COLUMNS = [f"C{i}" for i in range(1, 15)]
# Timedelta features (numeric).
FRAUD_D_COLUMNS = [f"D{i}" for i in range(1, 16)]
# Match flags (categorical, mostly T/F/nan).
FRAUD_M_COLUMNS = [f"M{i}" for i in range(1, 10)]
# Identity-table categorical/binary flags.
FRAUD_ID_CATEGORICAL_COLUMNS = [f"id_{i:02d}" for i in range(12, 39)] + [
    "DeviceType",
    "DeviceInfo",
]

FRAUD_CATEGORICAL_COLUMNS = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "addr1", "addr2"]
    + FRAUD_M_COLUMNS
    + FRAUD_ID_CATEGORICAL_COLUMNS
)

FRAUD_NUMERIC_COLUMNS = (
    ["TransactionAmt", "card1", "card2", "card3", "card5", "dist1", "dist2"]
    + FRAUD_C_COLUMNS
    + FRAUD_D_COLUMNS
    + FRAUD_V_COLUMNS
)

# ---------------------------------------------------------------------------
# Home Credit Default Risk
# ---------------------------------------------------------------------------

CREDIT_ID_COLUMN = "SK_ID_CURR"
CREDIT_TARGET_COLUMN = "TARGET"

CREDIT_CATEGORICAL_COLUMNS = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_TYPE_SUITE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START",
    "ORGANIZATION_TYPE",
    "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE",
    "WALLSMATERIAL_MODE",
    "EMERGENCYSTATE_MODE",
]

# Core numeric columns used by the baseline pipeline and the synthetic
# test fixtures. The full application_train.csv has ~120 columns; the
# remainder are picked up dynamically at load time via dtype inference
# rather than hardcoded here, since a hand-typed list of 120 columns is
# a common source of silent drift from the real schema.
CREDIT_CORE_NUMERIC_COLUMNS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "CNT_FAM_MEMBERS",
    "CNT_CHILDREN",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "REGION_POPULATION_RELATIVE",
    "DAYS_LAST_PHONE_CHANGE",
]

# Auxiliary relational tables joined on SK_ID_CURR (bureau, previous
# application) or SK_ID_PREV (POS/credit-card balances, installments).
# Aggregation into application-level features happens in Milestone 5.
CREDIT_AUX_TABLES = (
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "credit_card_balance",
    "installments_payments",
)
