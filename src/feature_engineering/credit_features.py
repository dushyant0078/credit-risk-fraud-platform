"""Auxiliary-table aggregation and ratio features for the credit
default dataset.

Home Credit's real signal is spread across six tables, all one-to-many
against `application_train` on SK_ID_CURR (bureau, bureau_balance,
previous_application, POS_CASH_balance, credit_card_balance,
installments_payments). Naively joining any of them onto the
application table would multiply rows, so each one is aggregated down
to one row per SK_ID_CURR first, using a shared groupby-aggregate
helper so five aggregations don't turn into five near-duplicate blocks
of code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.schema import CREDIT_ID_COLUMN


def aggregate_table(
    df: pd.DataFrame, group_key: str, agg_spec: dict[str, list[str]], prefix: str
) -> pd.DataFrame:
    """Generic groupby-aggregate: flattens the resulting MultiIndex
    columns and prefixes them so features from different source tables
    never collide after all the joins onto `application_train`.
    """
    present_spec = {col: fns for col, fns in agg_spec.items() if col in df.columns}
    grouped = df.groupby(group_key).agg(present_spec)
    grouped.columns = [f"{prefix}_{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def aggregate_bureau(
    bureau_df: pd.DataFrame, bureau_balance_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Aggregate the credit bureau history to one row per SK_ID_CURR."""
    bureau = bureau_df.copy()

    if bureau_balance_df is not None and not bureau_balance_df.empty:
        balance = bureau_balance_df.copy()
        balance["is_dpd"] = balance["STATUS"].isin(["1", "2", "3", "4", "5"]).astype("int8")
        balance_agg = aggregate_table(
            balance, "SK_ID_BUREAU", {"MONTHS_BALANCE": ["count", "min"]}, prefix="bb"
        )
        dpd_agg = (
            balance.groupby("SK_ID_BUREAU")["is_dpd"]
            .agg(["sum", "mean"])
            .rename(columns={"sum": "bb_dpd_count", "mean": "bb_dpd_rate"})
            .reset_index()
        )
        balance_features = balance_agg.merge(dpd_agg, on="SK_ID_BUREAU", how="left")
        bureau = bureau.merge(balance_features, on="SK_ID_BUREAU", how="left")

    bureau_agg = aggregate_table(
        bureau,
        CREDIT_ID_COLUMN,
        {
            "DAYS_CREDIT": ["count", "mean", "min"],
            "AMT_CREDIT_SUM": ["sum", "mean"],
            "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
            "CREDIT_DAY_OVERDUE": ["max", "mean"],
        },
        prefix="bureau",
    )

    active = (
        bureau[bureau["CREDIT_ACTIVE"] == "Active"]
        .groupby(CREDIT_ID_COLUMN)
        .size()
        .rename("bureau_active_credit_count")
        .reset_index()
    )
    bureau_agg = bureau_agg.merge(active, on=CREDIT_ID_COLUMN, how="left")
    bureau_agg["bureau_active_credit_count"] = bureau_agg["bureau_active_credit_count"].fillna(0)
    return bureau_agg


def aggregate_previous_application(prev_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate prior Home Credit applications to one row per SK_ID_CURR."""
    prev_agg = aggregate_table(
        prev_df,
        CREDIT_ID_COLUMN,
        {
            "AMT_APPLICATION": ["mean", "sum"],
            "AMT_CREDIT": ["mean", "sum"],
            "AMT_ANNUITY": ["mean"],
            "DAYS_DECISION": ["mean", "min"],
        },
        prefix="prev",
    )
    approval = prev_df.copy()
    approval["is_approved"] = (approval["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")
    approval_rate = (
        approval.groupby(CREDIT_ID_COLUMN)["is_approved"].mean().rename("prev_approval_rate")
    ).reset_index()
    return prev_agg.merge(approval_rate, on=CREDIT_ID_COLUMN, how="left")


def aggregate_pos_cash(pos_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate POS/cash loan monthly balances to one row per SK_ID_CURR."""
    return aggregate_table(
        pos_df,
        CREDIT_ID_COLUMN,
        {"SK_DPD": ["max", "mean"], "CNT_INSTALMENT": ["mean"]},
        prefix="pos",
    )


def aggregate_credit_card_balance(cc_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revolving credit-card balances to one row per SK_ID_CURR."""
    return aggregate_table(
        cc_df,
        CREDIT_ID_COLUMN,
        {
            "AMT_BALANCE": ["mean", "max"],
            "AMT_CREDIT_LIMIT_ACTUAL": ["mean"],
            "SK_DPD": ["max"],
        },
        prefix="cc",
    )


def aggregate_installments(inst_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate installment payment history to one row per SK_ID_CURR.

    Derives payment shortfall and lateness first (both need row-level
    subtraction before any aggregation makes sense).
    """
    df = inst_df.copy()
    df["payment_diff"] = df["AMT_INSTALMENT"] - df["AMT_PAYMENT"]
    df["days_late"] = df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]
    df["is_late"] = (df["days_late"] > 0).astype("int8")
    return aggregate_table(
        df,
        CREDIT_ID_COLUMN,
        {
            "payment_diff": ["mean", "sum"],
            "days_late": ["mean", "max"],
            "is_late": ["mean"],
        },
        prefix="inst",
    )


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Application-level ratio features — cheap, interpretable, and
    consistently among the top-importance features in public Home
    Credit solutions.
    """
    out = df.copy()
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(out.columns):
        out["credit_income_ratio"] = out["AMT_CREDIT"] / out["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(out.columns):
        out["annuity_income_ratio"] = out["AMT_ANNUITY"] / out["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"} <= set(out.columns):
        out["employed_birth_ratio"] = out["DAYS_EMPLOYED"] / out["DAYS_BIRTH"].replace(0, np.nan)
    if {"AMT_CREDIT", "AMT_GOODS_PRICE"} <= set(out.columns):
        out["credit_goods_ratio"] = out["AMT_CREDIT"] / out["AMT_GOODS_PRICE"].replace(0, np.nan)
    if {"AMT_ANNUITY", "AMT_CREDIT"} <= set(out.columns):
        out["annuity_credit_ratio"] = out["AMT_ANNUITY"] / out["AMT_CREDIT"].replace(0, np.nan)
    return out


def build_credit_features(
    application_df: pd.DataFrame,
    bureau_df: pd.DataFrame | None = None,
    bureau_balance_df: pd.DataFrame | None = None,
    previous_application_df: pd.DataFrame | None = None,
    pos_cash_df: pd.DataFrame | None = None,
    credit_card_df: pd.DataFrame | None = None,
    installments_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Full feature-engineering pipeline for the credit dataset.

    Every auxiliary table is optional — pass whichever ones you have.
    Applicants with no history in a given table get an explicit
    `has_<table>_history` flag rather than a silent NaN, since "no
    bureau history" is itself informative (often a younger or
    first-time applicant, not a random missing value).
    """
    out = add_ratio_features(application_df)

    aux_sources = (
        (bureau_df, lambda: aggregate_bureau(bureau_df, bureau_balance_df), "has_bureau_history"),
        (
            previous_application_df,
            lambda: aggregate_previous_application(previous_application_df),
            "has_previous_application_history",
        ),
        (pos_cash_df, lambda: aggregate_pos_cash(pos_cash_df), "has_pos_cash_history"),
        (
            credit_card_df,
            lambda: aggregate_credit_card_balance(credit_card_df),
            "has_credit_card_history",
        ),
        (installments_df, lambda: aggregate_installments(installments_df), "has_installments_history"),
    )

    for aux_df, agg_fn, presence_col in aux_sources:
        if aux_df is None or aux_df.empty:
            continue
        agg = agg_fn()
        out[presence_col] = out[CREDIT_ID_COLUMN].isin(agg[CREDIT_ID_COLUMN]).astype("int8")
        out = out.merge(agg, on=CREDIT_ID_COLUMN, how="left")

    return out
