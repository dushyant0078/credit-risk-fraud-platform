"""Leakage-safe categorical encoders: WOE, K-fold target encoding, frequency.

All encoders follow fit/transform and are meant to be fit ONLY on the
training split, then applied to validation/test — never fit on the
full dataset before splitting, which is the single most common source
of target leakage for both problems here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


class WOEEncoder(BaseEstimator, TransformerMixin):
    """Weight-of-Evidence encoding for a binary target.

    woe = ln( (% of non-events in category) / (% of events in category) )

    Categories are smoothed with `alpha` pseudo-observations to avoid
    infinite WOE on rare or single-class categories.
    """

    def __init__(self, columns: list[str], alpha: float = 0.5) -> None:
        self.columns = columns
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WOEEncoder":
        y = pd.Series(y).reset_index(drop=True)
        total_events = y.sum()
        total_non_events = (1 - y).sum()
        self.mappings_: dict[str, dict[object, float]] = {}
        self.global_woe_: dict[str, float] = {}

        for col in self.columns:
            if col not in X.columns:
                continue
            frame = pd.DataFrame({col: X[col].reset_index(drop=True), "y": y})
            grouped = frame.groupby(col, observed=True)["y"].agg(["sum", "count"])
            events = grouped["sum"] + self.alpha
            non_events = (grouped["count"] - grouped["sum"]) + self.alpha
            dist_events = events / (total_events + self.alpha * len(grouped))
            dist_non_events = non_events / (total_non_events + self.alpha * len(grouped))
            woe = np.log(dist_non_events / dist_events)
            self.mappings_[col] = woe.to_dict()
            self.global_woe_[col] = 0.0  # neutral WOE for unseen categories

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.columns:
            if col not in out.columns or col not in self.mappings_:
                continue
            mapping = self.mappings_[col]
            out[f"{col}_woe"] = (
                out[col].map(mapping).fillna(self.global_woe_[col]).astype("float32")
            )
        return out


class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Out-of-fold mean target encoding.

    Each training row's encoded value is computed from the OTHER folds
    only, so it never depends on its own target — that's what makes it
    leakage-safe when applied to the training set itself. The test set
    is encoded using the mapping fit on the full training data.
    """

    def __init__(
        self,
        columns: list[str],
        n_splits: int = 5,
        smoothing: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.columns = columns
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "KFoldTargetEncoder":
        y = pd.Series(y).reset_index(drop=True)
        self.global_mean_ = float(y.mean())
        self.full_mappings_: dict[str, dict[object, float]] = {}
        for col in self.columns:
            if col not in X.columns:
                continue
            self.full_mappings_[col] = self._smoothed_means(X[col].reset_index(drop=True), y)
        return self

    def _smoothed_means(self, series: pd.Series, y: pd.Series) -> dict[object, float]:
        stats = (
            pd.DataFrame({"cat": series.reset_index(drop=True), "y": y.reset_index(drop=True)})
            .groupby("cat", observed=True)["y"]
            .agg(["mean", "count"])
        )
        smoothed = (stats["mean"] * stats["count"] + self.global_mean_ * self.smoothing) / (
            stats["count"] + self.smoothing
        )
        return smoothed.to_dict()

    def transform_train(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Out-of-fold transform — use on the TRAINING set only."""
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)
        out = X.copy()
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for col in self.columns:
            if col not in X.columns:
                continue
            # float64 buffer during the fold loop — assigning float64 fold
            # results into a pre-typed float32 Series raises a dtype error
            # on newer pandas; cast to float32 once at the end instead.
            encoded = pd.Series(index=X.index, dtype="float64")
            for train_idx, val_idx in kfold.split(X):
                fold_mapping = self._smoothed_means(X[col].iloc[train_idx], y.iloc[train_idx])
                encoded.iloc[val_idx] = (
                    X[col].iloc[val_idx].map(fold_mapping).fillna(self.global_mean_)
                )
            out[f"{col}_te"] = encoded.astype("float32")
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform using the mapping fit on the full training set (val/test)."""
        out = X.copy()
        for col in self.columns:
            if col not in out.columns or col not in self.full_mappings_:
                continue
            out[f"{col}_te"] = (
                out[col].map(self.full_mappings_[col]).fillna(self.global_mean_).astype("float32")
            )
        return out


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its (training-set) occurrence frequency."""

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FrequencyEncoder":
        self.freq_maps_: dict[str, dict[object, float]] = {}
        for col in self.columns:
            if col not in X.columns:
                continue
            self.freq_maps_[col] = X[col].value_counts(normalize=True).to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.columns:
            if col not in out.columns or col not in self.freq_maps_:
                continue
            out[f"{col}_freq"] = out[col].map(self.freq_maps_[col]).fillna(0.0).astype("float32")
        return out
