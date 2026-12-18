"""Temporal cross-validation, tuning, and final holdout evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from queens_a4.features import FEATURE_NAMES
from queens_a4.preprocessing import make_preprocessor

SEED = 42
THRESHOLD = 0.5


@dataclass(frozen=True)
class Fold:
    train_index: np.ndarray
    validation_index: np.ndarray
    validation_month: int


def temporal_folds(frame: pd.DataFrame) -> list[Fold]:
    dates = pd.to_datetime(frame["sale_date"])
    if dates.dt.year.ne(2025).any() or dates.dt.month.gt(6).any():
        raise ValueError("Cross-validation input must contain only January-June 2025 targets")
    folds = []
    for validation_month in (4, 5, 6):
        validation_start = pd.Timestamp(year=2025, month=validation_month, day=1)
        validation_end = validation_start + pd.offsets.MonthBegin(1)
        train_index = np.flatnonzero((dates < validation_start).to_numpy())
        validation_index = np.flatnonzero(
            ((dates >= validation_start) & (dates < validation_end)).to_numpy()
        )
        if len(train_index) == 0 or len(validation_index) == 0:
            raise ValueError(
                f"Temporal fold for month {validation_month} has an empty train or validation set"
            )
        folds.append(Fold(train_index, validation_index, validation_month))
    return folds


def _classifier(name: str, params: dict[str, Any] | None = None):
    params = dict(params or {})
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEED)
    if name == "xgboost":
        defaults = {
            "n_estimators": 250,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": SEED,
        }
        defaults.update(params)
        return XGBClassifier(**defaults)
    if name == "lightgbm":
        defaults = {
            "n_estimators": 250,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "max_depth": -1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "verbosity": -1,
            "n_jobs": -1,
            "random_state": SEED,
        }
        defaults.update(params)
        return LGBMClassifier(**defaults)
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(
    model_name: str, params: dict[str, Any] | None = None
) -> Pipeline:
    return Pipeline(
        [("preprocess", make_preprocessor()), ("model", _classifier(model_name, params))]
    )


def _probabilities(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    probability = model.predict_proba(X.loc[:, FEATURE_NAMES])
    return probability[:, 1]


def cross_validate_model(
    frame: pd.DataFrame,
    model_name: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y = frame["label"].astype(int).to_numpy()
    X = frame.loc[:, FEATURE_NAMES]
    fold_results = []
    for fold in temporal_folds(frame):
        model = make_pipeline(model_name, params)
        model.fit(X.iloc[fold.train_index], y[fold.train_index])
        probability = _probabilities(model, X.iloc[fold.validation_index])
        fold_y = y[fold.validation_index]
        fold_results.append(
            {
                "validation_month": fold.validation_month,
                "train_rows": int(len(fold.train_index)),
                "validation_rows": int(len(fold.validation_index)),
                "roc_auc": float(roc_auc_score(fold_y, probability)),
                "average_precision": float(average_precision_score(fold_y, probability)),
            }
        )
    return {
        "folds": fold_results,
        "mean_roc_auc": float(np.mean([fold["roc_auc"] for fold in fold_results])),
        "mean_average_precision": float(
            np.mean([fold["average_precision"] for fold in fold_results])
        ),
    }


def tune_model(
    frame: pd.DataFrame, model_name: str, trials: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    if trials < 1:
        raise ValueError("Optuna trial count must be at least one")

    def objective(trial: optuna.Trial) -> float:
        if model_name == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            }
        elif model_name == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
                "num_leaves": trial.suggest_int("num_leaves", 7, 63),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            }
        else:
            raise ValueError(f"Optuna tuning is not configured for {model_name}")
        return cross_validate_model(frame, model_name, params)["mean_roc_auc"]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_params, {
        "best_value": float(study.best_value),
        "trials": int(len(study.trials)),
        "best_trial": int(study.best_trial.number),
    }


def evaluate_holdout(
    model: Pipeline, holdout: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    y = holdout["label"].astype(int).to_numpy()
    probability = _probabilities(model, holdout.loc[:, FEATURE_NAMES])
    predicted = (probability >= THRESHOLD).astype(int)
    precision, recall, thresholds = precision_recall_curve(y, probability)
    metrics = {
        "rows": int(len(holdout)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "threshold": THRESHOLD,
        "accuracy_at_threshold": float(np.mean(predicted == y)),
        "positive_share": float(np.mean(y)),
    }
    curve = {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
    }
    return metrics, curve


def train_selected_model(
    frame: pd.DataFrame, model_name: str, params: dict[str, Any]
) -> Pipeline:
    model = make_pipeline(model_name, params)
    model.fit(frame.loc[:, FEATURE_NAMES], frame["label"].astype(int))
    return model
