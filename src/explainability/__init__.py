"""Explainability: SHAP (global + local, tree-based models) and LIME
(model-agnostic local explanations — used where SHAP's fast tree path
doesn't apply, e.g. TabNet). See shap_utils.py and lime_utils.py for
why each is scoped the way it is; report.py assembles both into one
HTML report per dataset with a business-interpretation layer.
"""
