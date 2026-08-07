"""Tests for Milestone 9: MLflow tracking/registry helpers and the
end-to-end Hydra pipeline (called directly via run_pipeline(), not
through Hydra's CLI layer — that part is exercised manually via
`python -m src.pipelines.train_pipeline`, see the Milestone 9 summary).

Each test points at its own temporary SQLite tracking store so these
never touch the real mlflow.db used for the manual demo runs.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from omegaconf import OmegaConf

from src.models.train import train_one
from src.pipelines.mlflow_utils import (
    load_champion,
    log_training_run,
    promote_to_champion,
    set_tracking_uri,
)
from src.pipelines.train_pipeline import run_pipeline
from src.preprocessing.pipeline import build_credit_preprocessing


def test_log_training_run_records_params_and_metrics(tmp_path: Path, synthetic_credit_df):
    set_tracking_uri(f"sqlite:///{tmp_path}/test.db")
    run_id, version = log_training_run(
        experiment_name="test_experiment",
        dataset="credit",
        model_name="logistic_regression",
        params={"model": "logistic_regression"},
        metrics={"test_auc": 0.85},
    )
    assert run_id
    assert version is None  # no trained_model/register_as passed

    run = mlflow.get_run(run_id)
    assert run.data.params["model"] == "logistic_regression"
    assert run.data.metrics["test_auc"] == 0.85
    assert run.data.tags["dataset"] == "credit"


def test_register_and_promote_champion_round_trip(tmp_path: Path, synthetic_credit_df):
    set_tracking_uri(f"sqlite:///{tmp_path}/test.db")
    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one(
        "logistic_regression", result.X_train, result.y_train, result.X_test, result.y_test
    )

    _run_id, version = log_training_run(
        experiment_name="test_experiment",
        dataset="credit",
        model_name="logistic_regression",
        params={"model": "logistic_regression"},
        metrics={"test_auc": trained.test_auc},
        trained_model=trained,
        register_as="test_champion_model",
    )
    assert version == 1
    promote_to_champion("test_champion_model", version)

    loaded = load_champion("test_champion_model")
    from src.models.train import _to_numeric_arrays

    _, Xte, _, _ = _to_numeric_arrays(result.X_train, result.X_test, result.y_train, result.y_test)
    preds = loaded.predict(pd.DataFrame(Xte))
    assert preds.shape == (len(Xte),)
    assert ((preds >= 0) & (preds <= 1)).all()


def test_run_pipeline_end_to_end_credit(tmp_path: Path, monkeypatch):
    # Force the synthetic-data fallback regardless of local data/raw/ state,
    # and use a small, fast model roster so this test doesn't pay for TabNet.
    import src.pipelines.train_pipeline as pipeline_module

    original_train_all = pipeline_module.train_all
    monkeypatch.setattr(
        pipeline_module,
        "train_all",
        lambda X_train, y_train, X_test, y_test: original_train_all(
            X_train, y_train, X_test, y_test, model_names=("logistic_regression", "decision_tree")
        ),
    )

    cfg = OmegaConf.create(
        {
            "data": {"name": "home_credit_default_risk"},
            "paths": {"raw_data": str(tmp_path / "nonexistent_raw_dir")},
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path}/pipeline_test.db",
                "experiment_name": "pipeline_test",
            },
        }
    )
    best_model = run_pipeline(cfg)
    assert best_model in {"logistic_regression", "decision_tree"}

    set_tracking_uri(cfg.mlflow.tracking_uri)
    loaded = load_champion("credit_champion")
    assert loaded is not None
