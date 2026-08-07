"""Raw-data loaders for both datasets.

Run `scripts/download_data.sh` first to populate `data/raw/` before
calling these — they read directly from CSV and raise a clear
FileNotFoundError otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing.memory import optimize_dtypes
from src.preprocessing.schema import FRAUD_ID_COLUMN
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def load_fraud_data(raw_dir: str | Path) -> pd.DataFrame:
    """Load and left-join the IEEE-CIS transaction + identity tables.

    Not every transaction has identity data, so this is a LEFT join on
    `TransactionID` from the transaction table — matching how the
    competition itself evaluates.
    """
    raw_dir = Path(raw_dir)
    transaction_path = raw_dir / "train_transaction.csv"
    identity_path = raw_dir / "train_identity.csv"

    transaction = pd.read_csv(transaction_path)
    logger.info("Loaded %s: %s", transaction_path.name, transaction.shape)

    if identity_path.exists():
        identity = pd.read_csv(identity_path)
        logger.info("Loaded %s: %s", identity_path.name, identity.shape)
        merged = transaction.merge(identity, on=FRAUD_ID_COLUMN, how="left")
    else:
        logger.warning("%s not found; proceeding without identity features", identity_path)
        merged = transaction

    return optimize_dtypes(merged)


def load_credit_data(raw_dir: str | Path, include_aux_tables: bool = False) -> pd.DataFrame:
    """Load Home Credit's application_train.csv.

    Set `include_aux_tables=True` once the aggregation logic for
    bureau / previous_application / POS / credit-card / installments is
    implemented (Milestone 5). Naively joining those tables here would
    multiply rows (they're one-to-many on SK_ID_CURR), so aggregation
    has to happen first — intentionally out of scope for base
    preprocessing.
    """
    raw_dir = Path(raw_dir)
    application_path = raw_dir / "application_train.csv"
    application = pd.read_csv(application_path)
    logger.info("Loaded %s: %s", application_path.name, application.shape)

    if include_aux_tables:
        raise NotImplementedError(
            "Auxiliary table aggregation lands in Milestone 5 (feature engineering)"
        )

    return optimize_dtypes(application)
