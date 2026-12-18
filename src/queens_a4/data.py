"""Source loading, transaction eligibility, PLUTO joins, and rolling labels."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from queens_a4.features import FEATURE_NAMES, generate_features

EXPECTED_2025 = {
    "eligible_joined": 7908,
    "labeled": 7894,
    "jan_jun_labeled": 3750,
    "jan_jun_positive_share_pct": 54.1,
    "jul_dec_labeled": 4144,
    "jul_dec_positive_share_pct": 53.1,
}

SALE_COLUMNS = {
    "borough",
    "building_class_category",
    "block",
    "lot",
    "zip_code",
    "sale_price",
    "sale_date",
}
PLUTO_COLUMNS = {
    "borough",
    "borocode",
    "block",
    "lot",
    "zipcode",
    "yearbuilt",
    "lotarea",
    "bldgarea",
    "numfloors",
    "unitsres",
    "version",
}


def _clean_column_name(name: Any) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


def _normalize_zip(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    number = pd.to_numeric(text, errors="coerce")
    if pd.notna(number) and float(number).is_integer() and 0 <= number <= 99999:
        return f"{int(number):05d}"
    return text


def _lot_key(borocode: Any, block: Any, lot: Any) -> str | None:
    values = []
    for value in (borocode, block, lot):
        number = pd.to_numeric(value, errors="coerce")
        if pd.isna(number) or not float(number).is_integer():
            return None
        values.append(int(number))
    boro, block_number, lot_number = values
    if not (0 <= boro <= 9 and 0 <= block_number <= 99999 and 0 <= lot_number <= 9999):
        return None
    return f"{boro:01d}{block_number:05d}{lot_number:04d}"


def _load_sales(path: Path, source_year: int) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = pd.read_excel(path, header=6, engine="openpyxl")
    frame = frame.dropna(how="all")
    frame.columns = [_clean_column_name(column) for column in frame.columns]
    missing_columns = SALE_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path} is missing required sale columns: {sorted(missing_columns)}"
        )

    frame = frame[list(SALE_COLUMNS)].copy()
    frame["sale_reported_zip_code"] = frame["zip_code"].map(_normalize_zip)
    frame = frame.drop(columns="zip_code")
    frame["source_year"] = source_year
    frame["sale_date"] = pd.to_datetime(frame["sale_date"], errors="coerce")
    frame["sale_price"] = pd.to_numeric(frame["sale_price"], errors="coerce")
    frame["category"] = (
        frame["building_class_category"]
        .astype("string")
        .str.extract(r"^\s*(\d{2})", expand=False)
    )
    frame["tax_lot_key"] = frame.apply(
        lambda row: _lot_key(4, row["block"], row["lot"]), axis=1
    )
    eligible_mask = frame["category"].isin({"01", "02", "03"}) & (
        frame["sale_price"] >= 10000
    )
    counts = {
        "rows": int(len(frame)),
        "eligible_category_and_price": int(eligible_mask.sum()),
        "eligible_with_sale_date": int((eligible_mask & frame["sale_date"].notna()).sum()),
        "missing_or_invalid_sale_date": int(frame["sale_date"].isna().sum()),
        "missing_or_invalid_sale_price": int(frame["sale_price"].isna().sum()),
        "missing_or_invalid_category": int(frame["category"].isna().sum()),
        "missing_or_invalid_zip": int(
            (~frame["sale_reported_zip_code"].astype("string").str.fullmatch(r"\d{5}", na=False)).sum()
        ),
        "missing_tax_lot_key": int(frame["tax_lot_key"].isna().sum()),
    }
    return frame.loc[eligible_mask & frame["sale_date"].notna()].copy(), counts


def _load_pluto(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_csv(
        path,
        usecols=lambda name: _clean_column_name(name) in PLUTO_COLUMNS,
        dtype="string",
        low_memory=False,
        encoding="utf-8-sig",
    )
    frame.columns = [_clean_column_name(column) for column in frame.columns]
    missing_columns = PLUTO_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{path} is missing PLUTO columns: {sorted(missing_columns)}")

    version_values = sorted(frame["version"].dropna().unique().tolist())
    if version_values != ["24v2"]:
        raise ValueError(f"Expected PLUTO version 24v2, found {version_values}")
    frame = frame.loc[frame["borough"].str.upper().eq("QN")].copy()
    for column in ("yearbuilt", "lotarea", "bldgarea", "numfloors", "unitsres"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["tax_lot_key"] = frame.apply(
        lambda row: _lot_key(row["borocode"], row["block"], row["lot"]), axis=1
    )
    frame["zip_code"] = frame["zipcode"].str.strip()
    valid_keys = frame["tax_lot_key"].notna()
    duplicates = int(frame.loc[valid_keys, "tax_lot_key"].duplicated(keep=False).sum())
    invalid_zip = int((~frame["zip_code"].str.fullmatch(r"\d{5}", na=False)).sum())
    profile = {
        "version_values": version_values,
        "queens_rows": int(len(frame)),
        "missing_tax_lot_keys": int((~valid_keys).sum()),
        "duplicate_tax_lot_rows": duplicates,
        "invalid_zip_rows": invalid_zip,
        "missing_required_measurements": {
            column: int(frame[column].isna().sum())
            for column in ("yearbuilt", "lotarea", "bldgarea", "numfloors", "unitsres")
        },
    }
    if duplicates:
        duplicate_keys = frame.loc[
            frame["tax_lot_key"].duplicated(keep=False), "tax_lot_key"
        ].head(5).tolist()
        raise ValueError(
            "PLUTO Queens tax-lot keys are not unique; refusing an ambiguous join. "
            f"Example keys: {duplicate_keys}"
        )

    return frame[
        ["tax_lot_key", "zip_code", "yearbuilt", "lotarea", "bldgarea", "numfloors", "unitsres"]
    ], profile


def label_sales(
    sales: pd.DataFrame,
    minimum_comparisons: int = 20,
    window_definition: str = "calendar_months",
    target_years: set[int] | None = None,
) -> pd.DataFrame:
    """Label target years using eligible same-ZIP sales in the prior 12 months."""
    if minimum_comparisons < 1:
        raise ValueError("minimum_comparisons must be positive")
    if window_definition not in {"calendar_months", "365_days"}:
        raise ValueError("window_definition must be 'calendar_months' or '365_days'")
    required = {"sale_date", "sale_price", "zip_code"}
    if missing := required - set(sales.columns):
        raise ValueError(f"sales is missing columns required for labels: {sorted(missing)}")

    result = sales.copy()
    result["comparison_count"] = 0
    result["label"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    for _, group in result.groupby("zip_code", sort=False):
        ordered = group.sort_values("sale_date", kind="stable")
        dates = pd.DatetimeIndex(ordered["sale_date"])
        prices = ordered["sale_price"].to_numpy(dtype=float)
        counts = np.zeros(len(ordered), dtype=np.int64)
        labels = np.full(len(ordered), -1, dtype=np.int64)
        for index, sale_date in enumerate(dates):
            if window_definition == "calendar_months":
                start = sale_date - pd.DateOffset(months=12)
            else:
                start = sale_date - pd.Timedelta(days=365)
            end_index = dates.searchsorted(sale_date, side="left")
            start_index = dates.searchsorted(start, side="left")
            count = end_index - start_index
            counts[index] = count
            is_target_year = target_years is None or sale_date.year in target_years
            if count >= minimum_comparisons and is_target_year:
                median = float(np.median(prices[start_index:end_index]))
                labels[index] = int(prices[index] > median)
        result.loc[ordered.index, "comparison_count"] = counts
        result.loc[ordered.index, "label"] = pd.array(
            [pd.NA if label < 0 else label for label in labels], dtype="Int64"
        )
    return result


def acceptance_checks(labeled_2025: pd.DataFrame, eligible_joined_2025: int) -> dict[str, Any]:
    first_half = labeled_2025.loc[labeled_2025["sale_date"].dt.month <= 6]
    second_half = labeled_2025.loc[labeled_2025["sale_date"].dt.month >= 7]

    def positive_share(frame: pd.DataFrame) -> float | None:
        if frame.empty:
            return None
        return round(float(frame["label"].mean() * 100), 1)

    actual = {
        "eligible_joined": int(eligible_joined_2025),
        "labeled": int(len(labeled_2025)),
        "overall_positive_share_pct": round(
            float(labeled_2025["label"].mean() * 100), 1
        )
        if not labeled_2025.empty
        else None,
        "jan_jun_labeled": int(len(first_half)),
        "jan_jun_positive_share_pct": positive_share(first_half),
        "jul_dec_labeled": int(len(second_half)),
        "jul_dec_positive_share_pct": positive_share(second_half),
    }
    checks = {
        key: {
            "expected": expected,
            "actual": actual[key],
            "matches": actual[key] == expected,
        }
        for key, expected in EXPECTED_2025.items()
    }
    return {"actual": actual, "checks": checks}


def load_training_data(
    sales_2024_path: Path, sales_2025_path: Path, pluto_path: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and engineer eligible 2024-2025 rows; report A4 checks for 2025."""
    sales_2024, sales_2024_counts = _load_sales(sales_2024_path, 2024)
    sales_2025, sales_2025_counts = _load_sales(sales_2025_path, 2025)
    pluto, pluto_profile = _load_pluto(pluto_path)
    eligible = pd.concat([sales_2024, sales_2025], ignore_index=True)

    duplicate_transaction_rows = int(
        eligible.duplicated(["tax_lot_key", "sale_date", "sale_price"], keep=False).sum()
    )
    join_input = eligible.loc[eligible["tax_lot_key"].notna()].copy()
    joined = join_input.merge(
        pluto,
        on="tax_lot_key",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = int(joined["_merge"].ne("both").sum())
    matched_invalid_zip = int(
        (joined["_merge"].eq("both") & ~joined["zip_code"].str.fullmatch(r"\d{5}", na=False)).sum()
    )
    sale_pluto_zip_mismatches = int(
        (
            joined["_merge"].eq("both")
            & joined["sale_reported_zip_code"].notna()
            & joined["sale_reported_zip_code"].ne(joined["zip_code"])
        ).sum()
    )
    joined = joined.loc[
        joined["_merge"].eq("both") & joined["zip_code"].str.fullmatch(r"\d{5}", na=False)
    ].drop(columns="_merge")

    labeled_all = label_sales(joined, target_years={2025})
    labeled_365_days = label_sales(
        joined, window_definition="365_days", target_years={2025}
    )
    labeled_2025 = labeled_all.loc[labeled_all["label"].notna()].copy()
    labeled_model_rows = labeled_2025
    raw_features = []
    for row in labeled_model_rows.itertuples(index=False):
        raw_features.append(
            generate_features(
                {
                    "sale_date": row.sale_date,
                    "yearbuilt": row.yearbuilt,
                    "lotarea": row.lotarea,
                    "bldgarea": row.bldgarea,
                    "unitsres": row.unitsres,
                    "numfloors": row.numfloors,
                    "zip_historic_vol": row.comparison_count,
                }
            )
        )
    feature_frame = pd.DataFrame(
        raw_features, index=labeled_model_rows.index, columns=FEATURE_NAMES
    )
    dataset = pd.concat(
        [
            labeled_model_rows[
                ["sale_date", "source_year", "label", "comparison_count"]
            ].reset_index(drop=True),
            feature_frame.reset_index(drop=True),
        ],
        axis=1,
    )
    dataset["label"] = dataset["label"].astype("int8")

    acceptance = acceptance_checks(
        labeled_2025,
        int((joined["source_year"] == 2025).sum()),
    )
    example_row = labeled_2025.iloc[0]
    example_raw_input = {
        "sale_date": example_row["sale_date"].date().isoformat(),
        "yearbuilt": (
            None if pd.isna(example_row["yearbuilt"]) else float(example_row["yearbuilt"])
        ),
        "lotarea": None if pd.isna(example_row["lotarea"]) else float(example_row["lotarea"]),
        "bldgarea": (
            None if pd.isna(example_row["bldgarea"]) else float(example_row["bldgarea"])
        ),
        "unitsres": (
            None if pd.isna(example_row["unitsres"]) else float(example_row["unitsres"])
        ),
        "numfloors": (
            None if pd.isna(example_row["numfloors"]) else float(example_row["numfloors"])
        ),
        "zip_historic_vol": int(example_row["comparison_count"]),
    }
    diagnostics = {
        "source_rows": {
            "2024": sales_2024_counts,
            "2025": sales_2025_counts,
        },
        "pluto": pluto_profile,
        "eligible_transactions_before_join": int(len(eligible)),
        "joined_eligible_transactions": int(len(joined)),
        "unmatched_tax_lots": unmatched,
        "matched_with_invalid_zip": matched_invalid_zip,
        "sale_pluto_zip_mismatches": sale_pluto_zip_mismatches,
        "duplicate_transaction_rows": duplicate_transaction_rows,
        "join_cardinality": "many_to_one validated by pandas merge",
        "joined_2024": int((joined["source_year"] == 2024).sum()),
        "joined_2025": int((joined["source_year"] == 2025).sum()),
        "labeled_2025": int(len(labeled_2025)),
        "labeled_rows_365_day_window": {
            "2025": int(labeled_365_days["label"].notna().sum())
        },
        "2024_transactions_used_as_comparison_history": int(
            (joined["source_year"] == 2024).sum()
        ),
        "2024_target_labels_used_for_training": 0,
        "reason_2024_targets_excluded": (
            "No 2023 sales workbook is available to form complete preceding-12-month windows."
        ),
        "missing_feature_values": {
            feature: int(
                feature_frame.loc[labeled_model_rows["source_year"].eq(2025), feature]
                .isna()
                .sum()
            )
            for feature in FEATURE_NAMES
        },
        "example_raw_input": example_raw_input,
        "acceptance": acceptance,
    }
    return dataset, diagnostics
