"""Assembles Milestone 8 output: SHAP global + local explainability for
the best TREE-BASED model per dataset, plus a LIME local explanation
for the actual Milestone 7 winner (which may not be tree-based).

See shap_utils.py's docstring for why SHAP is scoped to tree models
specifically. This module also carries the one piece of genuine
business interpretation the spec calls for: translating the top SHAP
features into a plain-language statement, since "EXT_SOURCE_2 has the
highest mean |SHAP value|" means nothing to a credit-risk reviewer who
needs to write an adverse-action reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explainability.lime_utils import build_lime_explainer, explain_instance_html, two_class_predict_fn
from src.explainability.shap_utils import (
    compute_shap_values,
    global_importance_table,
    positive_class_base_value,
    render_bar_plot,
    render_dependence_plot,
    render_force_plot,
    render_summary_plot,
    render_waterfall_plot,
)

# Plain-language interpretation for the features a business reviewer is
# most likely to ask about. Deliberately not exhaustive — covers the
# features that show up as top-ranked most often on these two datasets.
FEATURE_INTERPRETATIONS: dict[str, str] = {
    "EXT_SOURCE_1": "an external credit bureau score (higher = lower risk)",
    "EXT_SOURCE_2": "an external credit bureau score (higher = lower risk)",
    "EXT_SOURCE_3": "an external credit bureau score (higher = lower risk)",
    "AMT_INCOME_TOTAL": "the applicant's stated total income",
    "AMT_CREDIT": "the size of the requested credit",
    "DAYS_EMPLOYED": "employment tenure (more negative = longer employed)",
    "DAYS_BIRTH": "applicant age (more negative = older)",
    "credit_income_ratio": "requested credit relative to income — a leverage signal",
    "TransactionAmt": "the transaction amount",
    "card1_amt_vs_rolling_mean_ratio": "how unusual this amount is versus the card's recent pattern",
    "card1_txn_count_before": "how many prior transactions this card has made",
}


def business_interpretation(importance_table: pd.DataFrame, top_n: int = 5) -> list[str]:
    """Turn the top-N SHAP-ranked features into plain-language bullets."""
    bullets = []
    for _, row in importance_table.head(top_n).iterrows():
        feature = row["feature"]
        note = FEATURE_INTERPRETATIONS.get(feature, "an engineered feature — see feature_engineering/schema.py")
        bullets.append(f"<b>{feature}</b> — {note}. Mean |SHAP| = {row['mean_abs_shap']:.3f}.")
    return bullets


def build_shap_section(
    model_name: str,
    estimator: object,
    X_sample: np.ndarray,
    feature_names: list[str],
    instance_idx: int = 0,
) -> tuple[dict[str, str], list[str]]:
    """Returns (html_snippets_by_section, business-interpretation bullets)."""
    shap_values = compute_shap_values(estimator, X_sample)
    importance_table = global_importance_table(shap_values, feature_names)
    base_value = positive_class_base_value(shap_values, instance_idx)
    top_feature = importance_table.iloc[0]["feature"]

    html_snippets = {
        "global_feature_importance_(bar)": render_bar_plot(shap_values, feature_names),
        "global_summary_(beeswarm)": render_summary_plot(shap_values, feature_names),
        f"dependence_plot_{top_feature}": render_dependence_plot(shap_values, feature_names, top_feature),
        "local_explanation_(waterfall,_one_instance)": render_waterfall_plot(
            shap_values, feature_names, instance_idx, base_value
        ),
        "local_explanation_(force,_same_instance)": render_force_plot(
            shap_values, feature_names, instance_idx, base_value
        ),
    }
    insights = [f"SHAP model: <b>{model_name}</b> (tree-based — exact TreeExplainer)."] + business_interpretation(
        importance_table
    )
    return html_snippets, insights


def build_lime_section(
    model_name: str,
    predict_positive_proba,
    X_train_sample: np.ndarray,
    instance: np.ndarray,
    feature_names: list[str],
) -> tuple[str, list[str]]:
    explainer = build_lime_explainer(X_train_sample, feature_names)
    predict_fn = two_class_predict_fn(predict_positive_proba)
    lime_html = explain_instance_html(explainer, predict_fn, instance, num_features=10)
    insights = [
        f"LIME model: <b>{model_name}</b> (model-agnostic — works regardless of model type, "
        "including non-tree models SHAP's fast path can't handle)."
    ]
    return lime_html, insights


def render_explainability_html(
    dataset_title: str,
    shap_model_name: str,
    shap_snippets: dict[str, str],
    shap_insights: list[str],
    lime_model_name: str,
    lime_html: str,
    lime_insights: list[str],
) -> str:
    parts = [
        "<html><head><meta charset='utf-8'>",
        f"<title>{dataset_title} — explainability</title>",
        "<style>body{font-family:-apple-system,sans-serif;max-width:1000px;"
        "margin:40px auto;padding:0 20px;color:#222;}"
        "h1{font-size:22px;} h2{font-size:15px;margin-top:36px;color:#444;}"
        "li{margin-bottom:6px;}</style>",
        "</head><body>",
        f"<h1>{dataset_title} — explainability</h1>",
        f"<h2>SHAP — {shap_model_name}</h2><ul>",
    ]
    parts += [f"<li>{i}</li>" for i in shap_insights]
    parts.append("</ul>")
    for name, html in shap_snippets.items():
        parts.append(f"<h2>{name.replace('_', ' ')}</h2>")
        parts.append(html)

    parts.append(f"<h2>LIME — {lime_model_name} (local, single instance)</h2><ul>")
    parts += [f"<li>{i}</li>" for i in lime_insights]
    parts.append("</ul>")
    parts.append(lime_html)

    parts.append("</body></html>")
    return "\n".join(parts)
