"""Leakage-safe feature preprocessing fitted within each training fold."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from queens_a4.features import FEATURE_NAMES


class FeatureWinsorizer(BaseEstimator, TransformerMixin):
    """Clip continuous inputs to training-fold quantiles."""

    def __init__(
        self, lower_quantile: float = 0.01, upper_quantile: float = 0.99
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FeatureWinsorizer":
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Winsorization quantiles must satisfy 0 <= lower < upper <= 1")
        input_names = (
            list(X.columns)
            if hasattr(X, "columns")
            else list(FEATURE_NAMES[: np.asarray(X).shape[1]])
        )
        self.clip_mask_ = np.array(
            [name != "sale_season" for name in input_names], dtype=bool
        )
        values = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(values, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(values, self.upper_quantile, axis=0)
        self.lower_bounds_ = np.where(np.isfinite(self.lower_bounds_), self.lower_bounds_, 0.0)
        self.upper_bounds_ = np.where(np.isfinite(self.upper_bounds_), self.upper_bounds_, 0.0)
        self.lower_bounds_[~self.clip_mask_] = -np.inf
        self.upper_bounds_[~self.clip_mask_] = np.inf
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "lower_bounds_"):
            raise RuntimeError("FeatureWinsorizer must be fitted before transform")
        return np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)


def make_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("winsorize", FeatureWinsorizer()),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", RobustScaler()),
        ]
    )
