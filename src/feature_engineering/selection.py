"""Feature selection: mutual information, Boruta-style selection, and
recursive feature elimination.

Boruta is implemented here directly (shadow-feature + Random Forest
importance comparison) rather than via the third-party `boruta`
package, which has had long stretches of poor scikit-learn-version
compatibility — the core algorithm is short enough to own directly
and keeps one less fragile dependency in the platform.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression


def select_by_mutual_information(
    X: pd.DataFrame, y: pd.Series, k: int = 20, random_state: int = 42
) -> list[str]:
    """Rank numeric features by mutual information with the target, return the top k."""
    numeric_X = X.select_dtypes(include=["number"]).fillna(0)
    scores = mutual_info_classif(numeric_X, y, random_state=random_state)
    ranked = pd.Series(scores, index=numeric_X.columns).sort_values(ascending=False)
    return ranked.head(k).index.tolist()


def select_by_rfe(
    X: pd.DataFrame,
    y: pd.Series,
    n_features_to_select: int = 20,
    estimator: object | None = None,
) -> list[str]:
    """Recursive feature elimination.

    Defaults to logistic regression for speed; pass any
    sklearn-compatible estimator (e.g. a LightGBM classifier) for the
    production model-selection run in Milestone 6.
    """
    numeric_X = X.select_dtypes(include=["number"]).fillna(0)
    if estimator is None:
        estimator = LogisticRegression(max_iter=200)
    n_select = min(n_features_to_select, numeric_X.shape[1])
    rfe = RFE(estimator, n_features_to_select=n_select)
    rfe.fit(numeric_X, y)
    return numeric_X.columns[rfe.support_].tolist()


def select_by_boruta(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 100,
    max_iter: int = 10,
    random_state: int = 42,
) -> list[str]:
    """Boruta-style selection.

    Each iteration shuffles a copy of every feature ("shadow"
    features), fits a Random Forest on real + shadow features
    together, and records a "hit" for any real feature whose
    importance exceeds the maximum shadow-feature importance for that
    iteration. A feature is confirmed if it hits in more than half the
    iterations — beating a randomly-shuffled version of itself most of
    the time is Boruta's definition of "genuinely predictive".
    """
    rng = np.random.default_rng(random_state)
    numeric_X = X.select_dtypes(include=["number"]).fillna(0)
    hits = pd.Series(0, index=numeric_X.columns)

    for i in range(max_iter):
        shadow = numeric_X.apply(lambda col: rng.permutation(col.to_numpy()))
        shadow.columns = [f"shadow_{c}" for c in numeric_X.columns]
        combined = pd.concat([numeric_X, shadow], axis=1)

        forest = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state + i, n_jobs=-1
        )
        forest.fit(combined, y)
        importances = pd.Series(forest.feature_importances_, index=combined.columns)
        shadow_max = importances[shadow.columns].max()
        hits += (importances[numeric_X.columns] > shadow_max).astype(int)

    confirmed = hits[hits > max_iter / 2].index.tolist()
    return confirmed
