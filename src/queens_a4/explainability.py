"""Training-only feature importance and train/holdout drift summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from queens_a4.features import FEATURE_NAMES


def feature_importance(model: Pipeline, training: pd.DataFrame) -> dict[str, Any]:
    X = training.loc[:, FEATURE_NAMES]
    y = training["label"].astype(int)
    permutation = permutation_importance(
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    transformed = model.named_steps["preprocess"].transform(X)
    explainer = shap.TreeExplainer(model.named_steps["model"])
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    if shap_values.ndim != 2 or shap_values.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Unexpected SHAP output shape: {shap_values.shape}")
    return {
        "permutation_importance": [
            {
                "feature": feature,
                "mean": float(mean),
                "std": float(std),
            }
            for feature, mean, std in zip(
                FEATURE_NAMES,
                permutation.importances_mean,
                permutation.importances_std,
                strict=True,
            )
        ],
        "mean_absolute_shap": [
            {
                "feature": feature,
                "mean_absolute_value": float(value),
            }
            for feature, value in zip(
                FEATURE_NAMES,
                np.mean(np.abs(shap_values), axis=0),
                strict=True,
            )
        ],
    }


def _psi(training: pd.Series, holdout: pd.Series) -> dict[str, float]:
    train_values = pd.to_numeric(training, errors="coerce").dropna().to_numpy(dtype=float)
    holdout_values = pd.to_numeric(holdout, errors="coerce").dropna().to_numpy(dtype=float)
    if len(train_values) == 0 or len(holdout_values) == 0:
        raise ValueError("Cannot calculate PSI for an empty feature distribution")
    boundaries = np.unique(np.quantile(train_values, np.linspace(0, 1, 11)))
    if len(boundaries) == 1:
        boundaries = np.array([boundaries[0] - 0.5, boundaries[0] + 0.5])
    else:
        boundaries[0] = -np.inf
        boundaries[-1] = np.inf
    train_counts = np.histogram(train_values, bins=boundaries)[0].astype(float)
    holdout_counts = np.histogram(holdout_values, bins=boundaries)[0].astype(float)
    train_share = np.clip(train_counts / train_counts.sum(), 1e-6, None)
    holdout_share = np.clip(holdout_counts / holdout_counts.sum(), 1e-6, None)
    psi = float(np.sum((holdout_share - train_share) * np.log(holdout_share / train_share)))
    return {
        "psi": psi,
        "training_missing_share": float(training.isna().mean()),
        "holdout_missing_share": float(holdout.isna().mean()),
        "training_distribution": {
            "p10": float(np.quantile(train_values, 0.1)),
            "median": float(np.quantile(train_values, 0.5)),
            "p90": float(np.quantile(train_values, 0.9)),
        },
        "holdout_distribution": {
            "p10": float(np.quantile(holdout_values, 0.1)),
            "median": float(np.quantile(holdout_values, 0.5)),
            "p90": float(np.quantile(holdout_values, 0.9)),
        },
    }


def feature_drift(
    training: pd.DataFrame, holdout: pd.DataFrame, importance: dict[str, Any]
) -> dict[str, Any]:
    top_features = [
        item["feature"]
        for item in sorted(
            importance["permutation_importance"],
            key=lambda item: item["mean"],
            reverse=True,
        )[:3]
    ]
    results = {}
    for feature in top_features:
        profile = _psi(training[feature], holdout[feature])
        psi = profile["psi"]
        if psi < 0.1:
            profile["interpretation"] = "little distribution change"
        elif psi < 0.25:
            profile["interpretation"] = "moderate distribution change"
        else:
            profile["interpretation"] = "substantial distribution change"
        results[feature] = profile
    return {
        "measure": "PSI with training-period decile bins; <0.1 little, 0.1-0.25 moderate, >0.25 substantial",
        "features": results,
    }
