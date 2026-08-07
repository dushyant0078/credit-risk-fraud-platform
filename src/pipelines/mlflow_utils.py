"""MLflow experiment tracking and model registry helpers.

`TrainedModelWrapper` wraps a `TrainedModel` (estimator + its optional
scaler — see src/models/train.py) in a single `mlflow.pyfunc.PythonModel`
so every one of the nine model types, including TabNet (which has no
native MLflow flavor), logs and registers through the same code path.
Serving always goes through `TrainedModel.predict_proba()`, so the
scaler for logistic regression / neural network is applied at
inference time automatically — the same fix from Milestone 7, now
carried through to the registry.

Local runs default to a SQLite-backed tracking store
(`sqlite:///mlflow.db`) rather than the plain filesystem store: MLflow
3.x's file store is in maintenance mode and refuses new experiments
outright (discovered empirically while building this milestone — see
notes.md if you want the full trace). The docker-compose MLflow
service instead points at Postgres, which was already the right choice
from Milestone 2.
"""

from __future__ import annotations

from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.models.train import TrainedModel
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_LOCAL_TRACKING_URI = "sqlite:///mlflow.db"


class TrainedModelWrapper(mlflow.pyfunc.PythonModel):
    """Adapts any `TrainedModel` to the mlflow.pyfunc interface."""

    def __init__(self, trained_model: TrainedModel) -> None:
        self.trained_model = trained_model

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> np.ndarray:
        X = (
            model_input.to_numpy(dtype="float32")
            if isinstance(model_input, pd.DataFrame)
            else np.asarray(model_input, dtype="float32")
        )
        return self.trained_model.predict_proba(X)


def set_tracking_uri(uri: str | None = None) -> None:
    mlflow.set_tracking_uri(uri or DEFAULT_LOCAL_TRACKING_URI)


def log_training_run(
    experiment_name: str,
    dataset: str,
    model_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    trained_model: TrainedModel | None = None,
    register_as: str | None = None,
) -> tuple[str, int | None]:
    """Log one run's params/metrics, optionally logging (and registering)
    the fitted model as an artifact. Returns (run_id, registered_version)
    — registered_version is None when `trained_model`/`register_as` weren't
    given.
    """
    mlflow.set_experiment(experiment_name)
    registered_version: int | None = None
    with mlflow.start_run(run_name=f"{dataset}-{model_name}") as run:
        mlflow.set_tags({"dataset": dataset, "model": model_name})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if trained_model is not None:
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=TrainedModelWrapper(trained_model),
                registered_model_name=register_as,
            )
            if register_as is not None:
                registered_version = int(info.registered_model_version)
        run_id = run.info.run_id
    logger.info("Logged run %s (%s / %s)", run_id, dataset, model_name)
    return run_id, registered_version


def promote_to_champion(registered_model_name: str, version: int) -> None:
    """Point the 'champion' alias at a specific registered model version —
    the MLflow 3.x replacement for the deprecated stage-based registry
    (Staging/Production stages were removed in favor of aliases+tags)."""
    client = MlflowClient()
    client.set_registered_model_alias(registered_model_name, "champion", version)
    logger.info("Promoted %s v%s to alias 'champion'", registered_model_name, version)


def load_champion(registered_model_name: str) -> Any:
    """Load whatever model version currently holds the 'champion' alias."""
    return mlflow.pyfunc.load_model(f"models:/{registered_model_name}@champion")
