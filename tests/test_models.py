"""Tests for the model registry and training orchestration.

Uses small/fast hyperparameters so the full nine-model comparison runs
quickly on the synthetic fixtures. Models are skipped gracefully (not
a test failure) if their optional dependency isn't installed — the
same behavior `train_all` uses in production.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.models.registry import MODEL_REGISTRY, build_model
from src.models.train import ALL_MODELS, train_all, train_one
from src.preprocessing.pipeline import build_credit_preprocessing, build_fraud_preprocessing


def test_registry_has_all_nine_models():
    expected = {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "neural_network",
        "lightgbm",
        "xgboost",
        "catboost",
        "tabnet",
    }
    assert expected <= set(MODEL_REGISTRY)


def test_build_model_unknown_name_raises():
    with pytest.raises(ValueError):
        build_model("not_a_real_model")


def test_train_one_logistic_regression(synthetic_credit_df):
    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one(
        "logistic_regression", result.X_train, result.y_train, result.X_test, result.y_test
    )
    assert 0.0 <= trained.train_auc <= 1.0
    assert 0.0 <= trained.test_auc <= 1.0


def test_train_all_fraud_returns_ranked_comparison(synthetic_fraud_df):
    result = build_fraud_preprocessing(synthetic_fraud_df)
    comparison, fitted = train_all(
        result.X_train,
        result.y_train,
        result.X_test,
        result.y_test,
        model_names=("logistic_regression", "decision_tree", "random_forest"),
    )
    assert isinstance(comparison, pd.DataFrame)
    assert list(comparison.columns) == ["model", "train_auc", "test_auc", "overfit_gap"]
    assert len(comparison) == 3
    # sorted descending by test_auc
    assert comparison["test_auc"].is_monotonic_decreasing
    assert set(fitted) == {"logistic_regression", "decision_tree", "random_forest"}


def test_neural_network_is_not_stuck_at_constant_prediction(synthetic_credit_df):
    """Regression test for the Milestone 6 scaling bug: unscaled features
    (SK_ID_CURR, raw income/credit amounts in the tens of thousands)
    saturated the MLP's weights and it always predicted 0.5. Both the
    MLP and logistic regression must show real discrimination once
    features are scaled."""
    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one(
        "neural_network", result.X_train, result.y_train, result.X_test, result.y_test
    )
    assert trained.test_auc > 0.65, "neural network AUC at/near 0.5 suggests unscaled features again"


def test_train_all_full_roster_at_least_covers_sklearn_models(synthetic_credit_df):
    """Whatever subset of ALL_MODELS has its dependency installed should
    train without error; the sklearn-native ones must always succeed."""
    result = build_credit_preprocessing(synthetic_credit_df)
    comparison, fitted = train_all(
        result.X_train, result.y_train, result.X_test, result.y_test, model_names=ALL_MODELS
    )
    always_available = {"logistic_regression", "decision_tree", "random_forest", "extra_trees", "neural_network"}
    assert always_available <= set(fitted)
    assert comparison["test_auc"].between(0, 1).all()


def test_trained_model_predict_proba_applies_its_own_scaler(synthetic_credit_df):
    """Regression test: TrainedModel.predict_proba() must apply the
    scaler it was fit with — calling .estimator.predict_proba() directly
    on unscaled data would silently feed a scale-sensitive model data on
    the wrong scale (see the Milestone 7 fix in train.py)."""
    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one(
        "logistic_regression", result.X_train, result.y_train, result.X_test, result.y_test
    )
    assert trained.scaler is not None

    from src.models.train import _to_numeric_arrays

    _, Xte, _, yte = _to_numeric_arrays(
        result.X_train, result.X_test, result.y_train, result.y_test
    )
    proba_via_wrapper = trained.predict_proba(Xte)
    proba_via_raw_unscaled = trained.estimator.predict_proba(Xte)[:, 1]
    # The two must differ meaningfully — if they don't, predict_proba()
    # silently stopped applying the scaler.
    assert abs(proba_via_wrapper - proba_via_raw_unscaled).mean() > 0.01

    # A tree model never gets a scaler at all.
    tree_trained = train_one(
        "random_forest", result.X_train, result.y_train, result.X_test, result.y_test
    )
    assert tree_trained.scaler is None
