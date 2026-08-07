"""Synthetic, schema-accurate sample data generators.

Used by the test suite and by local demo scripts (EDA reports, dashboard
preview) so the pipeline can be exercised end-to-end before the real
Kaggle datasets have been downloaded via scripts/download_data.sh.
Column names, dtypes, and missingness patterns mirror the real data;
values are randomly generated and carry no signal from the real
competitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_fraud_df(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 180, size=n)),
            "TransactionAmt": rng.exponential(50, size=n).round(2),
            "ProductCD": rng.choice(["W", "C", "R", "H", "S"], size=n, p=[0.5, 0.15, 0.15, 0.1, 0.1]),
            "card1": rng.integers(1000, 18000, size=n),
            "card2": rng.integers(100, 600, size=n).astype(float),
            "card4": rng.choice(["visa", "mastercard", None], size=n, p=[0.5, 0.4, 0.1]),
            "card6": rng.choice(["debit", "credit", None], size=n, p=[0.65, 0.3, 0.05]),
            "addr1": rng.integers(100, 500, size=n).astype(float),
            "dist1": rng.exponential(20, size=n).round(1),
            "P_emaildomain": rng.choice(
                ["gmail.com", "yahoo.com", "outlook.com", None], size=n, p=[0.5, 0.25, 0.15, 0.1]
            ),
            "C1": rng.poisson(3, size=n).astype(float),
            "C2": rng.poisson(4, size=n).astype(float),
            "D1": rng.integers(0, 500, size=n).astype(float),
            "D2": rng.integers(0, 500, size=n).astype(float),
            "M1": rng.choice(["T", "F", None], size=n),
            "M2": rng.choice(["T", "F", None], size=n),
            "isFraud": rng.choice([0, 1], size=n, p=[0.965, 0.035]),
        }
    )
    # Fraud skews toward larger amounts and certain product codes — a
    # deliberately injected pattern so EDA charts show something real.
    fraud_mask = df["isFraud"] == 1
    df.loc[fraud_mask, "TransactionAmt"] *= rng.uniform(1.5, 3.0, size=fraud_mask.sum())
    df.loc[df.sample(frac=0.1, random_state=seed + 1).index, "TransactionAmt"] = np.nan
    return df


def make_synthetic_credit_df(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100_000, 100_000 + n),
            "TARGET": rng.choice([0, 1], size=n, p=[0.92, 0.08]),
            "AMT_INCOME_TOTAL": rng.lognormal(11, 0.4, size=n),
            "AMT_CREDIT": rng.lognormal(12, 0.5, size=n),
            "AMT_ANNUITY": rng.lognormal(9.5, 0.4, size=n),
            "DAYS_BIRTH": -rng.integers(20 * 365, 65 * 365, size=n),
            "DAYS_EMPLOYED": -rng.integers(0, 40 * 365, size=n),
            "DAYS_REGISTRATION": -rng.integers(0, 30 * 365, size=n).astype(float),
            "CNT_CHILDREN": rng.poisson(0.7, size=n),
            "CNT_FAM_MEMBERS": rng.poisson(2.2, size=n).astype(float) + 1,
            "CODE_GENDER": rng.choice(["M", "F"], size=n),
            "FLAG_OWN_CAR": rng.choice(["Y", "N"], size=n, p=[0.35, 0.65]),
            "NAME_EDUCATION_TYPE": rng.choice(
                ["Secondary", "Higher education", None], size=n, p=[0.6, 0.35, 0.05]
            ),
            "NAME_INCOME_TYPE": rng.choice(
                ["Working", "Commercial associate", "Pensioner", "State servant"],
                size=n,
                p=[0.5, 0.25, 0.15, 0.1],
            ),
            "NAME_FAMILY_STATUS": rng.choice(
                ["Married", "Single / not married", "Civil marriage", "Widow"],
                size=n,
                p=[0.6, 0.2, 0.1, 0.1],
            ),
            "OCCUPATION_TYPE": rng.choice(
                ["Laborers", "Sales staff", "Core staff", "Managers", None],
                size=n,
                p=[0.3, 0.2, 0.2, 0.15, 0.15],
            ),
            "EXT_SOURCE_1": rng.uniform(0, 1, size=n),
            "EXT_SOURCE_2": rng.uniform(0, 1, size=n),
            "EXT_SOURCE_3": rng.uniform(0, 1, size=n),
        }
    )
    # Defaults skew toward lower external-source scores and lower income —
    # an injected pattern so the EDA plots show a real relationship.
    default_mask = df["TARGET"] == 1
    for col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        df.loc[default_mask, col] *= rng.uniform(0.4, 0.8, size=default_mask.sum())
    df.loc[default_mask, "AMT_INCOME_TOTAL"] *= rng.uniform(0.6, 0.9, size=default_mask.sum())
    df.loc[df.sample(frac=0.08, random_state=seed + 1).index, "AMT_INCOME_TOTAL"] = np.nan
    return df


# ---------------------------------------------------------------------------
# Synthetic auxiliary Home Credit tables, keyed to a given set of
# SK_ID_CURR values (typically make_synthetic_credit_df()["SK_ID_CURR"]).
# Used to exercise the Milestone 5 aggregation pipeline end-to-end.
# ---------------------------------------------------------------------------


def make_synthetic_bureau_df(sk_id_curr_values, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    bureau_id = 500_000
    for sk_id in sk_id_curr_values:
        for _ in range(rng.integers(0, 4)):
            records.append(
                {
                    "SK_ID_BUREAU": bureau_id,
                    "SK_ID_CURR": sk_id,
                    "CREDIT_ACTIVE": rng.choice(["Active", "Closed"], p=[0.4, 0.6]),
                    "DAYS_CREDIT": -rng.integers(0, 3000),
                    "AMT_CREDIT_SUM": rng.lognormal(10, 1),
                    "AMT_CREDIT_SUM_DEBT": rng.lognormal(9, 1),
                    "CREDIT_DAY_OVERDUE": rng.choice([0, 0, 0, 5, 30]),
                }
            )
            bureau_id += 1
    return pd.DataFrame.from_records(records)


def make_synthetic_bureau_balance_df(bureau_ids, seed: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for bid in bureau_ids:
        for m in range(rng.integers(1, 12)):
            records.append(
                {
                    "SK_ID_BUREAU": bid,
                    "MONTHS_BALANCE": -m,
                    "STATUS": rng.choice(["0", "1", "2", "C", "X"], p=[0.7, 0.1, 0.05, 0.1, 0.05]),
                }
            )
    return pd.DataFrame.from_records(records)


def make_synthetic_previous_application_df(sk_id_curr_values, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    prev_id = 900_000
    for sk_id in sk_id_curr_values:
        for _ in range(rng.integers(0, 3)):
            records.append(
                {
                    "SK_ID_PREV": prev_id,
                    "SK_ID_CURR": sk_id,
                    "NAME_CONTRACT_STATUS": rng.choice(
                        ["Approved", "Refused", "Canceled"], p=[0.7, 0.2, 0.1]
                    ),
                    "AMT_APPLICATION": rng.lognormal(11, 0.5),
                    "AMT_CREDIT": rng.lognormal(11, 0.5),
                    "AMT_ANNUITY": rng.lognormal(9, 0.4),
                    "DAYS_DECISION": -rng.integers(0, 2000),
                }
            )
            prev_id += 1
    return pd.DataFrame.from_records(records)


def make_synthetic_pos_cash_df(sk_id_curr_values, seed: int = 14) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for sk_id in sk_id_curr_values:
        for m in range(rng.integers(0, 6)):
            records.append(
                {
                    "SK_ID_CURR": sk_id,
                    "MONTHS_BALANCE": -m,
                    "SK_DPD": rng.choice([0, 0, 0, 5, 15]),
                    "CNT_INSTALMENT": rng.integers(6, 36),
                }
            )
    return pd.DataFrame.from_records(records)


def make_synthetic_credit_card_balance_df(sk_id_curr_values, seed: int = 15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for sk_id in sk_id_curr_values:
        for m in range(rng.integers(0, 6)):
            records.append(
                {
                    "SK_ID_CURR": sk_id,
                    "MONTHS_BALANCE": -m,
                    "AMT_BALANCE": rng.lognormal(8, 0.6),
                    "AMT_CREDIT_LIMIT_ACTUAL": rng.choice([50_000, 100_000, 150_000, 200_000]),
                    "SK_DPD": rng.choice([0, 0, 0, 5, 15]),
                }
            )
    return pd.DataFrame.from_records(records)


def make_synthetic_installments_df(sk_id_curr_values, seed: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for sk_id in sk_id_curr_values:
        for _ in range(rng.integers(0, 10)):
            days_instalment = -int(rng.integers(0, 1500))
            days_entry = days_instalment + int(rng.integers(-5, 15))
            amt_instalment = float(rng.lognormal(8, 0.4))
            amt_payment = amt_instalment * float(rng.uniform(0.8, 1.05))
            records.append(
                {
                    "SK_ID_CURR": sk_id,
                    "DAYS_INSTALMENT": days_instalment,
                    "DAYS_ENTRY_PAYMENT": days_entry,
                    "AMT_INSTALMENT": amt_instalment,
                    "AMT_PAYMENT": amt_payment,
                }
            )
    return pd.DataFrame.from_records(records)
