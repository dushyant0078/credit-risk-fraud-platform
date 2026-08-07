"""FastAPI backend for the credit risk and fraud detection platform.

`/health`, `/model-info`, and `/predict` are fully wired to the MLflow
model registry built in Milestone 9 — they load whichever model
currently holds the `champion` alias for the requested problem type
and serve real predictions from it, not stubs.

`/train` and `/retrain` are intentionally still NOT wired to run
synchronously over HTTP: `src.pipelines.train_pipeline.run_pipeline`
trains and compares all nine models, which can take minutes (longer
with TabNet) — blocking an HTTP request thread for that long is a
real anti-pattern, not a shortcut worth taking to make the endpoint
"work". A production version would enqueue this to a background job
(Celery, an SQS-backed worker, a Cloud Run job, etc.) and return a job
ID immediately; that queueing layer isn't built here. Until it is,
these two endpoints stay honest about not being wired, and the
actual pipeline is fully usable directly:
    python -m src.pipelines.train_pipeline data=fraud
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from mlflow.tracking import MlflowClient

from api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    ProblemType,
    TrainRequest,
    TrainResponse,
)
from src.utils.logging_utils import get_logger

logger = get_logger("api")

app = FastAPI(
    title="Credit Risk & Fraud Detection Platform",
    description=(
        "Serves credit default risk and transaction fraud predictions "
        "backed by an MLflow-registered model."
    ),
    version="0.1.0",
)

_REGISTRY_NAMES = {
    ProblemType.fraud: "fraud_champion",
    ProblemType.credit_default: "credit_champion",
}

# Loaded lazily on first request per problem type and cached — reloading
# a pyfunc model (which may unpickle a TabNet/torch object) on every
# request would add unnecessary latency to every single call.
_model_cache: dict[str, Any] = {}


def _tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def _get_champion(problem_type: ProblemType) -> Any:
    registry_name = _REGISTRY_NAMES[problem_type]
    if registry_name in _model_cache:
        return _model_cache[registry_name]

    mlflow.set_tracking_uri(_tracking_uri())
    try:
        model = mlflow.pyfunc.load_model(f"models:/{registry_name}@champion")
    except Exception as exc:  # registry unreachable, alias not set, etc.
        logger.error("Could not load champion model %s: %s", registry_name, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"No '{registry_name}' champion model is registered yet. "
                f"Run `python -m src.pipelines.train_pipeline data="
                f"{'fraud' if problem_type == ProblemType.fraud else 'credit'}` first."
            ),
        ) from exc
    _model_cache[registry_name] = model
    return model


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    """Basic service identification."""
    return {
        "service": "credit-risk-fraud-platform",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    """Liveness/readiness probe. Always returns 200 once the process is up."""
    return HealthResponse(status="ok", timestamp=datetime.now(timezone.utc))


@app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
def model_info(problem_type: ProblemType) -> ModelInfoResponse:
    """Metadata about the model currently holding the 'champion' alias."""
    registry_name = _REGISTRY_NAMES[problem_type]
    mlflow.set_tracking_uri(_tracking_uri())
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(registry_name, "champion")
        run = client.get_run(mv.run_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No '{registry_name}' champion model is registered yet.",
        ) from exc

    return ModelInfoResponse(
        problem_type=problem_type,
        model_name=run.data.tags.get("model", "unknown"),
        model_version=str(mv.version),
        trained_at=datetime.fromtimestamp(mv.creation_timestamp / 1000, tz=timezone.utc),
        metrics={k: float(v) for k, v in run.data.metrics.items()},
    )


@app.post("/predict", response_model=PredictionResponse, tags=["model"])
def predict(request: PredictionRequest) -> PredictionResponse:
    """Score one record against the champion model for its problem type.

    NOTE on training/serving skew: `request.features` here must already
    be in the fully preprocessed + encoded form the model was trained
    on (the WOE/frequency/target-encoded numeric columns from
    src/preprocessing/pipeline.py), not the raw transaction/application
    fields. Applying that same fitted preprocessing pipeline to raw
    input at serving time — rather than assuming the caller has already
    done it — is the next real gap to close here, and a common one:
    it requires persisting the fitted encoders (not just the model)
    from training and loading them alongside it.
    """
    model = _get_champion(request.problem_type)
    logger.info("Prediction requested for record_id=%s", request.record_id)

    X = pd.DataFrame([request.features])
    try:
        proba = model.predict(X)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not score the given features against the champion model: {exc}",
        ) from exc

    probability = float(np.asarray(proba).reshape(-1)[0])
    return PredictionResponse(
        record_id=request.record_id,
        problem_type=request.problem_type,
        probability=probability,
        prediction=int(probability >= 0.5),
        model_version=_REGISTRY_NAMES[request.problem_type],
    )


@app.post("/train", response_model=TrainResponse, tags=["model"])
def train(request: TrainRequest) -> TrainResponse:
    """Kick off a training run for the given dataset.

    Not wired for synchronous HTTP triggering — see the module
    docstring for why, and run the pipeline directly in the meantime:
        python -m src.pipelines.train_pipeline data=<fraud|credit>
    """
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=(
            "Not wired for synchronous HTTP triggering (would block the request "
            "for minutes) — run `python -m src.pipelines.train_pipeline` directly, "
            "or add a background job queue in front of this endpoint."
        ),
    )


@app.post("/retrain", response_model=TrainResponse, tags=["model"])
def retrain(request: TrainRequest) -> TrainResponse:
    """Trigger a retraining run against the current production data snapshot.

    Same status as /train — not wired synchronously. In production this
    is what src/monitoring/drift.py's `should_trigger_retrain()` would
    call, via a job queue, not directly over HTTP.
    """
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=(
            "Not wired for synchronous HTTP triggering — see src/monitoring/drift.py "
            "for the retrain-trigger logic this would be connected to via a job queue."
        ),
    )
