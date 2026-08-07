"""Tests for the FastAPI service.

`/predict` and `/model-info` now hit a real MLflow registry, so these
tests set MLFLOW_TRACKING_URI to an isolated temporary SQLite store
per test — never the real mlflow.db sitting in the project root from
manual Milestone 9 runs — and clear api.main's model cache between
tests, since it's a module-level dict that would otherwise leak a
model loaded under one test's tracking URI into the next.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.models.train import train_one
from src.pipelines.mlflow_utils import log_training_run, promote_to_champion, set_tracking_uri
from src.preprocessing.pipeline import build_credit_preprocessing


@pytest.fixture(autouse=True)
def _clear_model_cache():
    api_main._model_cache.clear()
    yield
    api_main._model_cache.clear()


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "credit-risk-fraud-platform"


def test_predict_503_when_no_champion_registered(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/empty.db")
    payload = {
        "record_id": "T1",
        "problem_type": "fraud",
        "features": {"TransactionAmt": 100.0},
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 503


def test_model_info_503_when_no_champion_registered(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/empty.db")
    response = client.get("/model-info", params={"problem_type": "credit_default"})
    assert response.status_code == 503


def test_predict_and_model_info_with_a_real_registered_champion(
    client: TestClient, tmp_path: Path, monkeypatch, synthetic_credit_df
) -> None:
    tracking_uri = f"sqlite:///{tmp_path}/populated.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    set_tracking_uri(tracking_uri)

    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one(
        "logistic_regression", result.X_train, result.y_train, result.X_test, result.y_test
    )
    _run_id, version = log_training_run(
        experiment_name="test",
        dataset="credit",
        model_name="logistic_regression",
        params={"model": "logistic_regression"},
        metrics={"test_auc": trained.test_auc},
        trained_model=trained,
        register_as="credit_champion",
    )
    promote_to_champion("credit_champion", version)

    info_response = client.get("/model-info", params={"problem_type": "credit_default"})
    assert info_response.status_code == 200
    body = info_response.json()
    assert body["model_name"] == "logistic_regression"
    assert isinstance(body["model_version"], str)  # regression: MLflow returns an int here
    assert "test_auc" in body["metrics"]

    numeric_cols = list(result.X_train.select_dtypes(include=["number"]).columns)
    features = {col: float(result.X_test.iloc[0][col]) for col in numeric_cols}
    predict_response = client.post(
        "/predict",
        json={"record_id": "A1", "problem_type": "credit_default", "features": features},
    )
    assert predict_response.status_code == 200
    body = predict_response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["prediction"] in (0, 1)


def test_train_and_retrain_are_explicitly_not_wired(client: TestClient) -> None:
    payload = {"problem_type": "fraud", "model_name": "lightgbm"}
    assert client.post("/train", json=payload).status_code == 501
    assert client.post("/retrain", json=payload).status_code == 501
