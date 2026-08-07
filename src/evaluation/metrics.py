"""Point-in-time classification metrics at a fixed threshold, plus the
two threshold-free ranking metrics (ROC-AUC, PR-AUC).

PR-AUC (average precision) matters more than ROC-AUC at this level of
class imbalance (single-digit-percent positive rate on both datasets):
ROC-AUC is computed against the true-negative rate, and with negatives
this dominant, a model can look good on ROC-AUC while still being
practically useless at finding the rare positive class. PR-AUC is
reported alongside it for every model specifically so that distinction
doesn't get lost in a single-number ranking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ClassificationMetrics:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    mcc: float
    balanced_accuracy: float
    roc_auc: float
    pr_auc: float
    tn: int
    fp: int
    fn: int
    tp: int


def compute_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> ClassificationMetrics:
    """Compute the full metric set at a given decision threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return ClassificationMetrics(
        threshold=threshold,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        mcc=matthews_corrcoef(y_true, y_pred) if len(set(y_pred)) > 1 else 0.0,
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_proba),
        pr_auc=average_precision_score(y_true, y_proba),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def compare_models_at_threshold(
    model_probas: dict[str, np.ndarray], y_true: np.ndarray, threshold: float = 0.5
) -> pd.DataFrame:
    """Full metric set for every model in `model_probas`, ranked by PR-AUC."""
    rows = [
        {"model": name, **asdict(compute_metrics(y_true, proba, threshold))}
        for name, proba in model_probas.items()
    ]
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
