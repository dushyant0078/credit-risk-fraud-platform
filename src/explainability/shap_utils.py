"""SHAP-based explainability, scoped to tree-based models.

`shap.TreeExplainer` is exact and fast for decision trees, random
forest, extra trees, LightGBM, XGBoost, and CatBoost — that's why this
milestone's SHAP coverage targets whichever TREE-BASED model scored
best in Milestone 7 for each dataset, rather than the overall winner.
TreeExplainer doesn't apply to TabNet or the MLP, and the
model-agnostic fallback (KernelExplainer) is orders of magnitude
slower for no real benefit here — LIME (lime_utils.py) already covers
model-agnostic local explanation, and gets pointed at the actual
Milestone 7 winner regardless of its type.

Charts render as static matplotlib images (SHAP's own plotting
library, not the Plotly builders used elsewhere) — recreating
waterfall/force/beeswarm layouts in Plotly would be pure
re-implementation of a well-tested, purpose-built library for no gain.
"""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

TREE_BASED_MODELS = {
    "decision_tree",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
    "catboost",
}


def compute_shap_values(estimator: object, X: np.ndarray) -> shap.Explanation:
    """SHAP values for a tree-based estimator on X (a numeric numpy array)."""
    explainer = shap.TreeExplainer(estimator)
    return explainer(X)


def _positive_class_values(shap_values: shap.Explanation) -> np.ndarray:
    """Normalize to a 2D (n_samples, n_features) array of positive-class
    SHAP values — sklearn tree classifiers return a 3D
    (n_samples, n_features, n_classes) array; LightGBM/XGBoost/CatBoost
    return 2D directly.
    """
    values = shap_values.values
    return values[:, :, 1] if values.ndim == 3 else values


def positive_class_base_value(shap_values: shap.Explanation, instance_idx: int = 0) -> float:
    """Extract a single scalar base value for the positive class at
    `instance_idx`. `base_values` shape varies by model family:
    LightGBM/XGBoost/CatBoost give one scalar per sample (1D array);
    sklearn tree ensembles (random forest, extra trees, decision tree)
    give one value per sample PER CLASS (2D array) — index [idx, 1] for
    the positive class, not [idx], which is itself a length-2 array and
    fails when something downstream tries to treat it as a scalar.
    """
    base_values = shap_values.base_values
    if np.ndim(base_values) == 0:
        return float(base_values)
    base_values = np.asarray(base_values)
    if base_values.ndim == 1:
        return float(base_values[instance_idx])
    return float(base_values[instance_idx, 1])


def global_importance_table(shap_values: shap.Explanation, feature_names: list[str]) -> pd.DataFrame:
    """Mean |SHAP value| per feature, sorted descending — the global
    feature-importance ranking."""
    values = _positive_class_values(shap_values)
    mean_abs = np.abs(values).mean(axis=0)
    return (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def _fig_to_base64_img(fig: "plt.Figure", tag_id: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img id="{tag_id}" src="data:image/png;base64,{encoded}" style="max-width:100%;"/>'


def render_summary_plot(shap_values: shap.Explanation, feature_names: list[str]) -> str:
    """Beeswarm summary plot — the global picture: which features matter,
    and whether high/low values push toward the positive class."""
    plt.close("all")
    values = _positive_class_values(shap_values)
    explanation = shap.Explanation(
        values=values,
        base_values=np.zeros(values.shape[0]),
        data=shap_values.data,
        feature_names=feature_names,
    )
    shap.plots.beeswarm(explanation, show=False, max_display=15)
    return _fig_to_base64_img(plt.gcf(), "shap-summary")


def render_bar_plot(shap_values: shap.Explanation, feature_names: list[str]) -> str:
    plt.close("all")
    values = _positive_class_values(shap_values)
    explanation = shap.Explanation(
        values=values,
        base_values=np.zeros(values.shape[0]),
        data=shap_values.data,
        feature_names=feature_names,
    )
    shap.plots.bar(explanation, show=False, max_display=15)
    return _fig_to_base64_img(plt.gcf(), "shap-bar")


def render_dependence_plot(shap_values: shap.Explanation, feature_names: list[str], feature: str) -> str:
    plt.close("all")
    values = _positive_class_values(shap_values)
    idx = feature_names.index(feature)
    explanation = shap.Explanation(
        values=values,
        base_values=np.zeros(values.shape[0]),
        data=shap_values.data,
        feature_names=feature_names,
    )
    shap.plots.scatter(explanation[:, idx], show=False)
    return _fig_to_base64_img(plt.gcf(), "shap-dependence")


def render_waterfall_plot(
    shap_values: shap.Explanation, feature_names: list[str], instance_idx: int, base_value: float
) -> str:
    """Waterfall plot for one instance — how each feature pushed this
    specific prediction away from the average (base_value)."""
    plt.close("all")  # shap.plots.force (matplotlib=True) leaves pyplot state
    # that breaks a subsequent waterfall call — always start from a clean slate.
    values = _positive_class_values(shap_values)
    explanation = shap.Explanation(
        values=values[instance_idx],
        base_values=base_value,
        data=shap_values.data[instance_idx],
        feature_names=feature_names,
    )
    shap.plots.waterfall(explanation, show=False, max_display=12)
    return _fig_to_base64_img(plt.gcf(), "shap-waterfall")


def render_force_plot(
    shap_values: shap.Explanation, feature_names: list[str], instance_idx: int, base_value: float
) -> str:
    """Force plot for the same instance — the same information as the
    waterfall plot, laid out as a single push/pull bar instead of steps.
    """
    plt.close("all")
    values = _positive_class_values(shap_values)
    shap.plots.force(
        base_value,
        values[instance_idx],
        shap_values.data[instance_idx],
        feature_names=feature_names,
        matplotlib=True,
        show=False,
    )
    # shap.plots.force(matplotlib=True) builds its own figure internally —
    # grab it via plt.gcf() AFTER the call, rather than pre-creating one and
    # passing it in, which produced a blank image (nothing was ever drawn
    # onto the figure we made ahead of time).
    return _fig_to_base64_img(plt.gcf(), "shap-force")
