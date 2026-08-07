"""Training orchestration.

Deeper evaluation — calibration, lift/gain curves, the business cost
matrix — is Milestone 7. This module only needs enough of a score
(ROC-AUC, train vs. test) to rank the nine models against each other
and catch obvious overfitting, which is what "compare every model"
requires at this stage.

Every model is fit on the same plain numpy arrays (not the raw
DataFrame) so that TabNet — which needs numpy, not pandas — doesn't
need a separate code path from the sklearn/GBM models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.models.registry import build_model
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Tree/boosting models are scale-invariant by construction (they split on
# thresholds, not distances or gradients through raw feature magnitude).
# Logistic regression and the MLP are not: unscaled features spanning
# -24K to 398K (see the SK_ID_CURR / income / credit columns) saturate the
# MLP's weights on the first forward pass and it never learns — every
# prediction collapses to 0.5. Scale for these two specifically.
SCALE_SENSITIVE_MODELS = {"logistic_regression", "neural_network"}

ALL_MODELS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "neural_network",
    "lightgbm",
    "xgboost",
    "catboost",
    "tabnet",
)

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"max_iter": 500, "class_weight": "balanced", "random_state": 42},
    "decision_tree": {"max_depth": 8, "min_samples_leaf": 20, "random_state": 42},
    "random_forest": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 10,
        "n_jobs": -1,
        "random_state": 42,
    },
    "extra_trees": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 10,
        "n_jobs": -1,
        "random_state": 42,
    },
    # early_stopping=False is deliberate: with this dataset's ~8% positive
    # rate, sklearn's default 10% validation carve-out has too few positive
    # examples to give a stable stopping signal, and training was halting
    # after ~15-30 iterations, well before convergence (see Milestone 6
    # notes). A higher alpha (L2) compensates for training the full
    # max_iter instead of stopping early.
    "neural_network": {
        "hidden_layer_sizes": (64, 32),
        "max_iter": 1000,
        "alpha": 1e-2,
        "early_stopping": False,
        "random_state": 42,
    },
    "lightgbm": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": -1,
        "random_state": 42,
        "verbosity": -1,
    },
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "eval_metric": "auc",
        "random_state": 42,
    },
    "catboost": {"iterations": 300, "learning_rate": 0.05, "depth": 6, "random_seed": 42},
    "tabnet": {"n_d": 8, "n_a": 8, "n_steps": 3, "gamma": 1.5, "seed": 42},
}


@dataclass
class TrainedModel:
    name: str
    estimator: Any
    scaler: Any | None
    train_auc: float
    test_auc: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Positive-class probability, applying this model's fitted
        scaler first if it has one — the same transform used at
        training time, never re-fit here. Callers (e.g. the Milestone 7
        evaluation script) should go through this rather than calling
        `.estimator.predict_proba` directly, or scale-sensitive models
        silently get unscaled inputs at inference."""
        X_input = self.scaler.transform(X) if self.scaler is not None else X
        return self.estimator.predict_proba(X_input)[:, 1]


def _to_numeric_arrays(
    X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    numeric_train = X_train.select_dtypes(include=["number"]).fillna(0)
    numeric_test = X_test.select_dtypes(include=["number"]).fillna(0)
    # align test columns to train columns in case of any mismatch
    numeric_test = numeric_test.reindex(columns=numeric_train.columns, fill_value=0)
    Xtr = numeric_train.to_numpy(dtype="float32")
    Xte = numeric_test.to_numpy(dtype="float32")
    ytr = y_train.to_numpy()
    yte = y_test.to_numpy()
    return Xtr, Xte, ytr, yte


def train_one(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict[str, Any] | None = None,
) -> TrainedModel:
    """Fit one model by registry name and score it on train and test."""
    Xtr, Xte, ytr, yte = _to_numeric_arrays(X_train, X_test, y_train, y_test)

    scaler = None
    if name in SCALE_SENSITIVE_MODELS:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)

    estimator = build_model(name, params or DEFAULT_PARAMS.get(name))

    if name == "tabnet":
        estimator.fit(
            Xtr,
            ytr,
            eval_set=[(Xte, yte)],
            eval_metric=["auc"],
            max_epochs=15,
            patience=5,
            batch_size=256,
            virtual_batch_size=64,
        )
    else:
        estimator.fit(Xtr, ytr)

    train_pred = estimator.predict_proba(Xtr)[:, 1]
    test_pred = estimator.predict_proba(Xte)[:, 1]
    train_auc = roc_auc_score(ytr, train_pred)
    test_auc = roc_auc_score(yte, test_pred)

    logger.info("%s: train AUC=%.4f, test AUC=%.4f", name, train_auc, test_auc)
    return TrainedModel(
        name=name, estimator=estimator, scaler=scaler, train_auc=train_auc, test_auc=test_auc
    )


def train_all(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_names: tuple[str, ...] = ALL_MODELS,
) -> tuple[pd.DataFrame, dict[str, TrainedModel]]:
    """Train every model in `model_names`, skipping any whose optional
    dependency isn't installed. Returns a comparison table sorted by
    test AUC, plus a dict of `TrainedModel` (estimator + its scaler, if
    any) keyed by name — use `TrainedModel.predict_proba()` rather than
    the raw estimator for any later inference, so scale-sensitive
    models get the same transform at inference that they got at
    training time.
    """
    rows = []
    fitted: dict[str, TrainedModel] = {}
    for name in model_names:
        try:
            result = train_one(name, X_train, y_train, X_test, y_test)
        except ImportError as exc:
            logger.warning("Skipping %s: optional dependency not installed (%s)", name, exc)
            continue
        rows.append(
            {
                "model": result.name,
                "train_auc": result.train_auc,
                "test_auc": result.test_auc,
                "overfit_gap": result.train_auc - result.test_auc,
            }
        )
        fitted[result.name] = result

    comparison = pd.DataFrame(rows).sort_values("test_auc", ascending=False).reset_index(drop=True)
    return comparison, fitted
