"""Tests for Milestone 8: SHAP (tree-based), LIME (model-agnostic),
and report assembly.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.explainability.lime_utils import build_lime_explainer, explain_instance_html, two_class_predict_fn
from src.explainability.report import (
    build_lime_section,
    build_shap_section,
    business_interpretation,
    render_explainability_html,
)
from src.explainability.shap_utils import (
    TREE_BASED_MODELS,
    compute_shap_values,
    global_importance_table,
    render_bar_plot,
    render_dependence_plot,
    render_force_plot,
    render_summary_plot,
    render_waterfall_plot,
)
from src.models.train import _to_numeric_arrays, train_one
from src.preprocessing.pipeline import build_credit_preprocessing, build_fraud_preprocessing


@pytest.fixture()
def fitted_lightgbm(synthetic_credit_df):
    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one("lightgbm", result.X_train, result.y_train, result.X_test, result.y_test)
    Xtr, Xte, ytr, yte = _to_numeric_arrays(
        result.X_train, result.X_test, result.y_train, result.y_test
    )
    feature_names = list(result.X_train.select_dtypes(include=["number"]).columns)
    return trained, Xtr, Xte, feature_names


def test_tree_based_models_set_matches_registry_reality():
    # Every name in TREE_BASED_MODELS must be one TreeExplainer actually supports —
    # a smoke check against the same nine-model roster used elsewhere.
    assert TREE_BASED_MODELS <= {
        "logistic_regression", "decision_tree", "random_forest", "extra_trees",
        "neural_network", "lightgbm", "xgboost", "catboost", "tabnet",
    }
    assert "logistic_regression" not in TREE_BASED_MODELS
    assert "tabnet" not in TREE_BASED_MODELS


def test_compute_shap_values_and_global_importance(fitted_lightgbm):
    trained, Xtr, Xte, feature_names = fitted_lightgbm
    shap_values = compute_shap_values(trained.estimator, Xte[:50])
    table = global_importance_table(shap_values, feature_names)
    assert len(table) == len(feature_names)
    assert (table["mean_abs_shap"] >= 0).all()
    # sorted descending
    assert table["mean_abs_shap"].is_monotonic_decreasing


def test_positive_class_base_value_handles_both_sklearn_and_gbm_shapes(synthetic_credit_df):
    """Regression test: sklearn tree ensembles (random forest, extra
    trees) return a 2D (n_samples, n_classes) base_values array, while
    LightGBM/XGBoost/CatBoost return 1D (n_samples,). Extracting the
    positive-class scalar must work for both — this is what broke on
    the fraud dataset, whose best tree model was random_forest."""
    from src.explainability.shap_utils import positive_class_base_value

    result = build_credit_preprocessing(synthetic_credit_df)
    Xtr, Xte, ytr, yte = _to_numeric_arrays(
        result.X_train, result.X_test, result.y_train, result.y_test
    )

    rf_trained = train_one("random_forest", result.X_train, result.y_train, result.X_test, result.y_test)
    rf_shap = compute_shap_values(rf_trained.estimator, Xte[:30])
    assert isinstance(positive_class_base_value(rf_shap, 0), float)

    lgb_trained = train_one("lightgbm", result.X_train, result.y_train, result.X_test, result.y_test)
    lgb_shap = compute_shap_values(lgb_trained.estimator, Xte[:30])
    assert isinstance(positive_class_base_value(lgb_shap, 0), float)


def test_shap_plots_render_nonempty_images(fitted_lightgbm):
    trained, Xtr, Xte, feature_names = fitted_lightgbm
    shap_values = compute_shap_values(trained.estimator, Xte[:50])
    table = global_importance_table(shap_values, feature_names)
    base_value = shap_values.base_values
    base_value = float(base_value) if not hasattr(base_value, "__len__") else float(base_value[0])

    # Deliberately called in an order that previously corrupted shared
    # matplotlib state (force before waterfall) — regression coverage for
    # the Milestone 8 plt.close("all") fix.
    force_html = render_force_plot(shap_values, feature_names, 0, base_value)
    waterfall_html = render_waterfall_plot(shap_values, feature_names, 0, base_value)
    summary_html = render_summary_plot(shap_values, feature_names)
    bar_html = render_bar_plot(shap_values, feature_names)
    dep_html = render_dependence_plot(shap_values, feature_names, table.iloc[0]["feature"])

    for html in (force_html, waterfall_html, summary_html, bar_html, dep_html):
        assert "<img" in html
        assert "base64," in html
        # a blank white PNG at this size is a few hundred bytes; real
        # rendered content is tens of KB — this is what would have caught
        # the blank-force-plot bug before it shipped.
        b64_payload = html.split("base64,")[1].split('"')[0]
        assert len(b64_payload) > 2000, "suspiciously small image — likely blank"


def test_business_interpretation_returns_bullets_for_top_features(fitted_lightgbm):
    trained, Xtr, Xte, feature_names = fitted_lightgbm
    shap_values = compute_shap_values(trained.estimator, Xte[:50])
    table = global_importance_table(shap_values, feature_names)
    bullets = business_interpretation(table, top_n=3)
    assert len(bullets) == 3
    assert all("Mean |SHAP|" in b for b in bullets)


def test_build_shap_section_end_to_end(fitted_lightgbm):
    trained, Xtr, Xte, feature_names = fitted_lightgbm
    snippets, insights = build_shap_section("lightgbm", trained.estimator, Xte[:50], feature_names)
    assert len(snippets) == 5
    assert "global_feature_importance_(bar)" in snippets
    assert "global_summary_(beeswarm)" in snippets
    assert "local_explanation_(waterfall,_one_instance)" in snippets
    assert "local_explanation_(force,_same_instance)" in snippets
    assert any(key.startswith("dependence_plot_") for key in snippets)
    assert len(insights) >= 1


def test_lime_explains_any_model_including_non_tree(synthetic_credit_df):
    result = build_credit_preprocessing(synthetic_credit_df)
    trained = train_one(
        "neural_network", result.X_train, result.y_train, result.X_test, result.y_test
    )
    Xtr, Xte, ytr, yte = _to_numeric_arrays(
        result.X_train, result.X_test, result.y_train, result.y_test
    )
    feature_names = list(result.X_train.select_dtypes(include=["number"]).columns)

    explainer = build_lime_explainer(Xtr, feature_names)
    predict_fn = two_class_predict_fn(trained.predict_proba)
    html = explain_instance_html(explainer, predict_fn, Xte[0], num_features=6)
    assert "<html" in html or "<div" in html
    assert len(html) > 1000


def test_build_lime_section_wraps_insights(fitted_lightgbm):
    trained, Xtr, Xte, feature_names = fitted_lightgbm
    html, insights = build_lime_section("lightgbm", trained.predict_proba, Xtr, Xte[0], feature_names)
    assert len(html) > 1000
    assert any("model-agnostic" in i for i in insights)


def test_render_explainability_html_is_well_formed(fitted_lightgbm):
    trained, Xtr, Xte, feature_names = fitted_lightgbm
    shap_snippets, shap_insights = build_shap_section(
        "lightgbm", trained.estimator, Xte[:50], feature_names
    )
    lime_html, lime_insights = build_lime_section(
        "lightgbm", trained.predict_proba, Xtr, Xte[0], feature_names
    )
    full_html = render_explainability_html(
        "Test dataset", "lightgbm", shap_snippets, shap_insights, "lightgbm", lime_html, lime_insights
    )
    assert "<html>" in full_html
    assert "SHAP" in full_html
    assert "LIME" in full_html
