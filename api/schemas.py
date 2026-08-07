"""Pydantic schemas for the FastAPI service.

`PredictionRequest.features` is intentionally a generic mapping for now —
it will be replaced with the concrete, validated feature schema once
feature engineering (Milestone 5) fixes the final feature set for each
of the two problems (fraud vs. credit default).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ProblemType(str, Enum):
    fraud = "fraud"
    credit_default = "credit_default"


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime


class PredictionRequest(BaseModel):
    record_id: str = Field(..., description="Transaction ID or application ID")
    problem_type: ProblemType
    features: dict[str, Any] = Field(
        ..., description="Raw feature values for the record to score"
    )


class PredictionResponse(BaseModel):
    record_id: str
    problem_type: ProblemType
    probability: float = Field(..., ge=0.0, le=1.0)
    prediction: int = Field(..., description="0 or 1 at the deployed threshold")
    model_version: str


class TrainRequest(BaseModel):
    problem_type: ProblemType
    model_name: str = Field(..., description="Config name under configs/model/")


class TrainResponse(BaseModel):
    run_id: str
    status: str


class ModelInfoResponse(BaseModel):
    problem_type: ProblemType
    model_name: str
    model_version: str
    trained_at: datetime
    metrics: dict[str, float]
