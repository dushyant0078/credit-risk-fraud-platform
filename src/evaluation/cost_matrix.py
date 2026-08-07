"""Business cost-matrix evaluation and threshold optimization.

Ties back to the Milestone 1 business framing: a missed fraud (false
negative) costs more per instance than a false decline (false
positive), and for credit default, false negatives are loan losses
while false positives are forgone interest margin on a good loan.
"Best AUC" and "best threshold for the business" are different
questions — this module answers the second one.

The default cost ratios below are ILLUSTRATIVE, not calibrated to real
unit economics — they encode the qualitative claim from Milestone 1
(FN costs more than FP, more so for fraud than credit) so the
threshold-optimization code has something real to run against. Before
this goes near a production decision, `CostMatrix` should be
constructed from actual chargeback amounts, average transaction/loan
values, and margin data from the business.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


@dataclass
class CostMatrix:
    cost_tp: float = 0.0
    cost_tn: float = 0.0
    cost_fp: float = 1.0
    cost_fn: float = 5.0


# Illustrative starting points — see module docstring. Fraud's FN:FP ratio
# is steeper than credit's because a missed fraudulent transaction is a
# full loss, while a missed default is a partial loss net of recovery.
FRAUD_COST_MATRIX = CostMatrix(cost_tp=0.0, cost_tn=0.0, cost_fp=1.0, cost_fn=10.0)
CREDIT_COST_MATRIX = CostMatrix(cost_tp=0.0, cost_tn=0.0, cost_fp=1.0, cost_fn=5.0)


def compute_expected_cost(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float, cost_matrix: CostMatrix
) -> float:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (
        tp * cost_matrix.cost_tp
        + tn * cost_matrix.cost_tn
        + fp * cost_matrix.cost_fp
        + fn * cost_matrix.cost_fn
    )


def cost_curve(
    y_true: np.ndarray, y_proba: np.ndarray, cost_matrix: CostMatrix, n_thresholds: int = 100
) -> pd.DataFrame:
    """Expected cost at each of `n_thresholds` candidate decision thresholds."""
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    costs = [compute_expected_cost(y_true, y_proba, t, cost_matrix) for t in thresholds]
    return pd.DataFrame({"threshold": thresholds, "expected_cost": costs})


def find_optimal_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, cost_matrix: CostMatrix, n_thresholds: int = 100
) -> tuple[float, float]:
    """Grid-search the threshold that minimizes total expected cost.

    Returns (best_threshold, best_expected_cost).
    """
    curve = cost_curve(y_true, y_proba, cost_matrix, n_thresholds)
    best_row = curve.loc[curve["expected_cost"].idxmin()]
    return float(best_row["threshold"]), float(best_row["expected_cost"])
