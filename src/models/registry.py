"""Model factory registry.

One place that knows how to build each of the nine algorithms from a
plain params dict, so training code stays config-driven
(`configs/model/*.yaml`) instead of hardcoding hyperparameters per
model. The gradient-boosting and TabNet builders import their library
lazily, inside the function body — that keeps this module importable
even in an environment where one of those optional, heavier
dependencies isn't installed; `train.train_all()` catches the
resulting `ImportError` per-model and skips it rather than failing
the whole comparison run.
"""

from __future__ import annotations

from typing import Any, Callable

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def _build_logistic_regression(params: dict[str, Any]) -> LogisticRegression:
    return LogisticRegression(**params)


def _build_decision_tree(params: dict[str, Any]) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(**params)


def _build_random_forest(params: dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(**params)


def _build_extra_trees(params: dict[str, Any]) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(**params)


def _build_neural_network(params: dict[str, Any]) -> MLPClassifier:
    return MLPClassifier(**params)


def _build_lightgbm(params: dict[str, Any]) -> Any:
    import lightgbm as lgb

    return lgb.LGBMClassifier(**params)


def _build_xgboost(params: dict[str, Any]) -> Any:
    import xgboost as xgb

    return xgb.XGBClassifier(**params)


def _build_catboost(params: dict[str, Any]) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(**params, verbose=False)


def _build_tabnet(params: dict[str, Any]) -> Any:
    from pytorch_tabnet.tab_model import TabNetClassifier

    return TabNetClassifier(**params)


MODEL_REGISTRY: dict[str, Callable[[dict[str, Any]], Any]] = {
    "logistic_regression": _build_logistic_regression,
    "decision_tree": _build_decision_tree,
    "random_forest": _build_random_forest,
    "extra_trees": _build_extra_trees,
    "neural_network": _build_neural_network,
    "lightgbm": _build_lightgbm,
    "xgboost": _build_xgboost,
    "catboost": _build_catboost,
    "tabnet": _build_tabnet,
}


def build_model(name: str, params: dict[str, Any] | None = None) -> Any:
    """Instantiate a model by registry name with the given params dict."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Known models: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](params or {})
