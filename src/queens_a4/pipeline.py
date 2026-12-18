"""Command-line entry point for the reproducible A4 pipeline."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from queens_a4 import __version__
from queens_a4.data import load_training_data
from queens_a4.explainability import feature_drift, feature_importance
from queens_a4.features import FEATURE_NAMES, generate_features
from queens_a4.reporting import write_report
from queens_a4.training import (
    THRESHOLD,
    cross_validate_model,
    evaluate_holdout,
    temporal_folds,
    train_selected_model,
    tune_model,
)

ROOT = Path(__file__).resolve().parents[2]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, default=_json_default, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_pipeline(
    sales_2024: Path,
    sales_2025: Path,
    pluto: Path,
    output_dir: Path,
    report_path: Path,
    trials: int,
) -> None:
    dataset, diagnostics = load_training_data(sales_2024, sales_2025, pluto)
    dates = pd.to_datetime(dataset["sale_date"])
    training = dataset.loc[dates < pd.Timestamp("2025-07-01")].copy()
    holdout = dataset.loc[
        (dates >= pd.Timestamp("2025-07-01"))
        & (dates < pd.Timestamp("2026-01-01"))
    ].copy()
    if training.empty or holdout.empty:
        raise ValueError("Both January-June training and July-December holdout rows are required")
    temporal_folds(training)
    diagnostics["training_feature_quantiles"] = {
        feature: {
            str(percentile): (
                None
                if pd.isna(value := training[feature].quantile(percentile))
                else float(value)
            )
            for percentile in (0.01, 0.5, 0.99)
        } | {
            "minimum": float(training[feature].min()),
            "maximum": float(training[feature].max()),
        }
        for feature in FEATURE_NAMES
    }

    config_path = ROOT / "configs" / "experiments.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    experiments = []

    baseline = cross_validate_model(training, "decision_tree")
    experiments.append(
        {
            "name": "tree_baseline",
            "model": "decision_tree",
            "expected_outcome": config["experiments"][0]["expected_outcome"],
            "results": baseline,
        }
    )

    default_parameters = {
        "xgboost": {},
        "lightgbm": {},
    }
    default_results = {}
    for model_name, experiment_name, config_index in (
        ("xgboost", "xgboost_default", 1),
        ("lightgbm", "lightgbm_default", 2),
    ):
        results = cross_validate_model(training, model_name, default_parameters[model_name])
        default_results[model_name] = results
        experiments.append(
            {
                "name": experiment_name,
                "model": model_name,
                "expected_outcome": config["experiments"][config_index]["expected_outcome"],
                "results": results,
            }
        )

    tuned: dict[str, dict[str, Any]] = {}
    for model_name, experiment_name, config_index in (
        ("xgboost", "xgboost_optuna", 3),
        ("lightgbm", "lightgbm_optuna", 4),
    ):
        params, study = tune_model(training, model_name, trials)
        results = cross_validate_model(training, model_name, params)
        tuned[model_name] = {"params": params, "results": results}
        experiments.append(
            {
                "name": experiment_name,
                "model": model_name,
                "expected_outcome": config["experiments"][config_index]["expected_outcome"],
                "optuna": study,
                "best_params": params,
                "results": results,
            }
        )

    selected_model = max(
        tuned, key=lambda name: tuned[name]["results"]["mean_roc_auc"]
    )
    selected_params = tuned[selected_model]["params"]
    model = train_selected_model(training, selected_model, selected_params)
    holdout_metrics, pr_curve = evaluate_holdout(model, holdout)
    importance = feature_importance(model, training)
    drift = feature_drift(training, holdout, importance)

    example_source = diagnostics.pop("example_raw_input", None)
    if example_source is None:
        raise ValueError("No row is available for the required inference example")
    example_features = generate_features(example_source)
    example_probability = float(
        model.predict_proba(pd.DataFrame([example_features], columns=FEATURE_NAMES))[0, 1]
    )
    example = {
        "raw_property_input": example_source,
        "generated_features": example_features,
        "predicted_probability": example_probability,
        "predicted_class": int(example_probability >= THRESHOLD),
        "threshold": THRESHOLD,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "selected_model.joblib"
    joblib.dump(model, model_path)
    training_dates = pd.to_datetime(training["sale_date"])
    metadata = {
        "model_version": f"queens-a4-{__version__}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_date_range": {
            "start": training_dates.min().date().isoformat(),
            "end": training_dates.max().date().isoformat(),
        },
        "pluto_dataset_version": "24v2",
        "feature_names": list(FEATURE_NAMES),
        "classification_threshold": THRESHOLD,
        "selection_metric": "mean January-June cross-validation ROC-AUC",
        "selected_model": selected_model,
        "selected_parameters": selected_params,
        "seed": 42,
    }
    _write_json(output_dir / "acceptance_checks.json", diagnostics)
    _write_json(
        output_dir / "experiment_results.json",
        {
            "selection_metric": metadata["selection_metric"],
            "secondary_metric": "average_precision",
            "cv_period": "2025-01 through 2025-06",
            "holdout_period": "2025-07 through 2025-12",
            "experiments": experiments,
            "selected_model": selected_model,
            "selected_parameters": selected_params,
            "holdout_metrics": holdout_metrics,
            "precision_recall_curve": pr_curve,
        },
    )
    _write_json(output_dir / "model_metadata.json", metadata)
    _write_json(output_dir / "feature_importance.json", importance)
    _write_json(output_dir / "feature_drift.json", drift)
    _write_json(ROOT / "reports" / "example_prediction.json", example)
    write_report(
        report_path,
        diagnostics,
        experiments,
        selected_model,
        selected_params,
        holdout_metrics,
        importance,
        drift,
    )
    print(f"Selected model: {selected_model}")
    print(f"Selection metric: {metadata['selection_metric']}")
    print(f"Holdout ROC-AUC: {holdout_metrics['roc_auc']:.4f}")
    print(f"Report: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales-2024", type=Path, default=Path("data/raw/2024_queens.xlsx"))
    parser.add_argument("--sales-2025", type=Path, default=Path("data/raw/2025_queens.xlsx"))
    parser.add_argument("--pluto", type=Path, default=Path("data/raw/pluto_24v2.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--report", type=Path, default=Path("reports/A4.md"))
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    run_pipeline(
        args.sales_2024,
        args.sales_2025,
        args.pluto,
        args.output_dir,
        args.report,
        args.trials,
    )


if __name__ == "__main__":
    main()
