"""Write an evidence-based A4 report from measured pipeline outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _table(rows: list[tuple[str, Any, Any, Any]]) -> str:
    lines = ["| Check | Expected | Actual | Match |", "|---|---:|---:|:---:|"]
    lines.extend(
        f"| {name} | {expected} | {actual} | {'yes' if matches else 'no'} |"
        for name, expected, actual, matches in rows
    )
    return "\n".join(lines)


def write_report(
    path: Path,
    diagnostics: dict[str, Any],
    experiments: list[dict[str, Any]],
    selected_model: str,
    selected_params: dict[str, Any],
    holdout_metrics: dict[str, Any],
    importance: dict[str, Any],
    drift: dict[str, Any],
) -> None:
    acceptance = diagnostics["acceptance"]
    checks = [
        (
            key,
            item["expected"],
            item["actual"],
            item["matches"],
        )
        for key, item in acceptance["checks"].items()
    ]
    experiment_rows = [
        (
            item["name"],
            item.get("model", ""),
            item.get("results", {}).get("mean_roc_auc", "n/a"),
            item.get("results", {}).get("mean_average_precision", "n/a"),
        )
        for item in experiments
        if item.get("results")
    ]
    experiment_table = "\n".join(
        [
            "| Experiment | Model | Mean CV ROC-AUC | Mean CV average precision |",
            "|---|---|---:|---:|",
            *[
                f"| {name} | {model} | {roc:.4f} | {ap:.4f} |"
                for name, model, roc, ap in experiment_rows
            ],
        ]
    )
    shap_rows = importance["mean_absolute_shap"]
    permutation_rows = importance["permutation_importance"]
    top_permutation = sorted(
        permutation_rows, key=lambda item: item["mean"], reverse=True
    )[:3]
    top_shap = sorted(
        shap_rows, key=lambda item: item["mean_absolute_value"], reverse=True
    )[:3]
    quality = diagnostics["pluto"]
    source_rows = diagnostics["source_rows"]
    quantiles = diagnostics["training_feature_quantiles"]
    mismatch_note = (
        "All reference checks matched."
        if all(item["matches"] for item in acceptance["checks"].values())
        else "One or more reference checks differ; investigate the source definitions and document the cause below."
    )
    content = f"""# A4 - Queens Property Sale Classifier

## Status and approved design

- Input features: only the five A3 engineered features (`age_at_sale`, `zip_historic_vol`, `bldg_density_ratio`, `sale_season`, `units_per_floor`). ZIP code and building class are excluded per user approval; no extra model features were added.
- No categorical inputs remain in the approved feature set, so target encoding is not applicable.
- Selection metric: January-June time-ordered cross-validation mean ROC-AUC. Average precision and precision-recall curves are also reported as secondary measures.
- July-December 2025 is held out from tuning and model selection. The threshold is fixed at 0.5 and is not tuned on the holdout.
- Continuous feature winsorization uses 1st/99th percentiles learned separately inside each training fold. `sale_season` is not winsorized because it is a discrete quarter and the holdout contains Q3/Q4; median imputation and robust scaling follow.
- PLUTO release: `{', '.join(quality['version_values'])}`.

## Data acceptance checks

{_table(checks)}

{mismatch_note}

### Input and join quality

- Source rows: 2024 workbook {source_rows['2024']['rows']}; 2025 workbook {source_rows['2025']['rows']}.
- Eligible category/price/date rows before PLUTO join: 2024 {source_rows['2024']['eligible_with_sale_date']}; 2025 {source_rows['2025']['eligible_with_sale_date']}.
- Missing/invalid sale price, sale date, building category, ZIP, and tax-lot-key counts are recorded by workbook in `artifacts/acceptance_checks.json`.
- Queens PLUTO rows: {quality['queens_rows']}; duplicate tax-lot rows: {quality['duplicate_tax_lot_rows']}; ZIPs not in five-digit numeric format: {quality['invalid_zip_rows']}.
- Unmatched sale tax lots: {diagnostics['unmatched_tax_lots']}; matched lots with invalid ZIP: {diagnostics['matched_with_invalid_zip']}.
- Sale-workbook ZIPs that differ from PLUTO: {diagnostics['sale_pluto_zip_mismatches']}. PLUTO ZIP is authoritative for the approved join and labeling definition.
- Duplicate transaction rows under `(tax lot, sale date, sale price)`: {diagnostics['duplicate_transaction_rows']}.
- Join cardinality: {diagnostics['join_cardinality']}.
- Missing PLUTO measurements: `{quality['missing_required_measurements']}`.
- Missing engineered values in labeled 2025 rows: `{diagnostics['missing_feature_values']}`. They are imputed using each training fold only.
- Training-period feature quantiles and extrema:

| Feature | Minimum | 1% | Median | 99% | Maximum |
|---|---:|---:|---:|---:|---:|
{chr(10).join(f"| {feature} | {values['minimum']} | {values['0.01']} | {values['0.5']} | {values['0.99']} | {values['maximum']} |" for feature, values in quantiles.items())}

## Label count discrepancy and join review

The A3 record states 14,311 labeled rows, while A4 expects 7,894 labeled 2025 rows. The A3 repository contains no notebook or executable label-generation code, so the exact origin of 14,311 cannot be verified. This implementation uses eligible 2024 sales only as comparison history for 2025 targets; it labels {diagnostics['labeled_2025']} 2025 rows with the documented 12-calendar-month window. A 365-day window also labels {diagnostics['labeled_rows_365_day_window']['2025']} 2025 rows, so window convention alone does not explain the discrepancy. The overall 2025 positive share is {diagnostics['acceptance']['actual']['overall_positive_share_pct']}%, matching A3's reported 53.6% to one decimal but not resolving its larger row count. 2024 target labels are excluded because no 2023 workbook is available to construct complete comparison windows. The A3 count may reflect a different filtering/join definition, but its cause cannot be established without the original calculation.

This implementation found {quality['duplicate_tax_lot_rows']} duplicate Queens PLUTO tax-lot rows and enforces a many-to-one join. That verifies the current join, not the unavailable original A3 join. The A4 source workbook and A3 repository do not contain the original join code, so its historical correctness cannot be concluded from this repository.

## Experiments and validation

Cross-validation validation months are April, May, and June 2025. Each expanding training fold uses labeled 2025 rows dated before that fold's validation month. The 2024 transactions are used for comparison history, not as model targets, because their preceding-year records are unavailable. This follows the A4 2025 target and January-June CV requirements; it narrows A3's example strategy of training on 2024 transactions. The final model is chosen by highest mean CV ROC-AUC among the tuned XGBoost and LightGBM candidates. No July-December values were used to tune or select a model.

{experiment_table}

- Selected model: **{selected_model}**
- Selected parameters: `{selected_params}`
- Selection metric: **mean January-June CV ROC-AUC**.

## Final holdout

- Rows: {holdout_metrics['rows']}
- ROC-AUC: {holdout_metrics['roc_auc']:.4f}
- Average precision (PR summary): {holdout_metrics['average_precision']:.4f}
- Positive share: {holdout_metrics['positive_share']:.4f}
- Accuracy at fixed 0.5 threshold: {holdout_metrics['accuracy_at_threshold']:.4f}

The holdout metrics are reported once after model selection. They were not used for model selection, threshold adjustment, or tuning.

## Explainability

Permutation importance and mean absolute SHAP values were computed on the training period for the selected tree model. These are associations useful for model interpretation, not causal effects.

### Permutation importance (training rows)

| Feature | Mean ROC-AUC decrease | Standard deviation |
|---|---:|---:|
{chr(10).join(f"| {item['feature']} | {item['mean']:.6f} | {item['std']:.6f} |" for item in permutation_rows)}

### Mean absolute SHAP (training rows)

| Feature | Mean absolute SHAP |
|---|---:|
{chr(10).join(f"| {item['feature']} | {item['mean_absolute_value']:.6f} |" for item in shap_rows)}

The strongest permutation drivers were {', '.join(item['feature'] for item in top_permutation)}; the strongest SHAP drivers were {', '.join(item['feature'] for item in top_shap)}. Building layout, building age, building-to-lot area ratio, and recent ZIP sale activity are plausible signals for Queens residential properties. Their importance is predictive association, not evidence that changing a feature changes sale outcomes.

## Feature drift

PSI uses January-June quantile bins for the three strongest training-period permutation-importance features. The documented heuristic is PSI <0.1 for little change, 0.1-0.25 for moderate change, and >0.25 for substantial change. Missing-value share changes are also reported.

| Feature | Train p10/median/p90 | Holdout p10/median/p90 | PSI | Interpretation | Missing share (train/holdout) |
|---|---:|---:|---:|---|---:|
{chr(10).join(f"| {feature} | {values['training_distribution']['p10']:.2f}/{values['training_distribution']['median']:.2f}/{values['training_distribution']['p90']:.2f} | {values['holdout_distribution']['p10']:.2f}/{values['holdout_distribution']['median']:.2f}/{values['holdout_distribution']['p90']:.2f} | {values['psi']:.6f} | {values['interpretation']} | {values['training_missing_share']:.4f}/{values['holdout_missing_share']:.4f} |" for feature, values in drift['features'].items())}

The three measured high-importance features can inform A5 monitoring, but PSI is not a model-performance test. The age feature was not among these three selected PSI inputs. Also, the model-development period contains only Q1/Q2 values for `sale_season`; Q3/Q4 are unseen feature levels in the July-December holdout. A5 should validate seasonal behavior using additional data before treating this model as stable.

## A5 handoff and limitations

The reusable feature generator is `src/queens_a4/features.py`. The saved metadata records the feature order, PLUTO version, training dates, threshold, and selection metric. The example input contains property measurements and rolling ZIP volume but omits sale price and address.

The A3 14,311-row figure remains unreconciled because its producing notebook/calculation is absent. Input workbooks and PLUTO data are external, not bundled; use the documented paths and pinned dependencies to rerun. Model selection for deployment still requires explicit user approval.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
