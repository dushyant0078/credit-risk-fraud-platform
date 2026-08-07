"""LIME-based local explanations.

Model-agnostic — unlike shap_utils.py's TreeExplainer, LIME works
against any `predict_proba`-shaped function, which is why it's the
tool used to explain the actual Milestone 7 winner even when that
winner isn't tree-based (TabNet, the neural network).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from lime.lime_tabular import LimeTabularExplainer


def build_lime_explainer(
    X_train: np.ndarray,
    feature_names: list[str],
    class_names: tuple[str, str] = ("negative", "positive"),
) -> LimeTabularExplainer:
    return LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=list(class_names),
        mode="classification",
        discretize_continuous=True,
    )


def two_class_predict_fn(predict_positive_proba: Callable[[np.ndarray], np.ndarray]) -> Callable:
    """Wrap a positive-class-only predict function (like
    `TrainedModel.predict_proba`) into the (n_samples, 2) shape LIME expects.
    """

    def _predict(X: np.ndarray) -> np.ndarray:
        pos = predict_positive_proba(X)
        return np.column_stack([1 - pos, pos])

    return _predict


def explain_instance_html(
    explainer: LimeTabularExplainer,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    instance: np.ndarray,
    num_features: int = 10,
) -> str:
    """Explain one instance and return LIME's own self-contained HTML
    snippet — no re-implementation of its chart needed."""
    exp = explainer.explain_instance(instance, predict_fn, num_features=num_features)
    return exp.as_html()
