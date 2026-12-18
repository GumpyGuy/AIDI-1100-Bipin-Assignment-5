import csv
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from queens_a4.features import FEATURE_NAMES
from queens_a5.api import DEFAULT_METADATA, DEFAULT_MODEL, create_app
from queens_a5.ingest import import_data


@pytest.fixture
def imported_fixture(tmp_path):
    pluto_path = tmp_path / "pluto.csv"
    sales_path = tmp_path / "sales.csv"
    database_path = tmp_path / "a5.sqlite"
    rejects_path = tmp_path / "rejects.csv"
    pluto_rows = [
        {
            "bbl": "4012340001",
            "address": "123-45 SAMPLE STREET",
            "zipcode": "11375",
            "yearbuilt": "1945",
            "lotarea": "1800",
            "bldgarea": "1224",
            "unitsres": "1",
            "numfloors": "2",
            "version": "24v2",
        },
        {
            "bbl": "4012340002",
            "address": "125-01 DUPLICATE AVENUE",
            "zipcode": "11375",
            "yearbuilt": "1980",
            "lotarea": "2000",
            "bldgarea": "1500",
            "unitsres": "2",
            "numfloors": "2",
            "version": "24v2",
        },
        {
            "bbl": "4012340003",
            "address": "125-01 DUPLICATE AVE",
            "zipcode": "11375",
            "yearbuilt": "1981",
            "lotarea": "2100",
            "bldgarea": "1600",
            "unitsres": "2",
            "numfloors": "2",
            "version": "24v2",
        },
        {
            "bbl": "4012340004",
            "address": "130-01 BAD ZIP ROAD",
            "zipcode": "not-a-zip",
            "yearbuilt": "1950",
            "lotarea": "1000",
            "bldgarea": "800",
            "unitsres": "1",
            "numfloors": "1",
            "version": "24v2",
        },
    ]
    with pluto_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=pluto_rows[0].keys())
        writer.writeheader()
        writer.writerows(pluto_rows)

    start = date(2024, 4, 15)
    sales_rows = [
        {
            "block": "1234",
            "lot": "1",
            "building_class_category": "01 ONE FAMILY DWELLINGS",
            "sale_price": str(100000 + index),
            "sale_date": (start + timedelta(days=index)).isoformat(),
        }
        for index in range(69)
    ]
    sales_rows += [
        {
            "block": "1234",
            "lot": "1",
            "building_class_category": "01 ONE FAMILY DWELLINGS",
            "sale_price": "100000",
            "sale_date": start.isoformat(),
        },
        {
            "block": "1234",
            "lot": "1",
            "building_class_category": "01 ONE FAMILY DWELLINGS",
            "sale_price": "110000",
            "sale_date": "not-a-date",
        },
    ]
    with sales_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sales_rows[0].keys())
        writer.writeheader()
        writer.writerows(sales_rows)

    counts = import_data(pluto_path, sales_path, database_path, rejects_path)
    return {
        "database": database_path,
        "rejects": rejects_path,
        "counts": counts,
        "pluto": pluto_path,
        "sales": sales_path,
    }


def _client(imported_fixture):
    model = joblib.load(DEFAULT_MODEL)
    app = create_app(
        metadata_path=DEFAULT_METADATA,
        database_path=imported_fixture["database"],
        model=model,
    )
    return TestClient(app)


def test_import_contract_rejects_bad_rows_and_rerun_replaces_data(imported_fixture):
    counts = imported_fixture["counts"]
    assert counts == {"lots_loaded": 3, "sales_loaded": 69, "records_rejected": 3}

    with imported_fixture["rejects"].open(encoding="utf-8", newline="") as stream:
        rejects = list(csv.DictReader(stream))
    assert {row["reason"] for row in rejects} == {
        "invalid_zip",
        "duplicate_transaction",
        "invalid_sale_date",
    }
    bad_pluto = next(row for row in rejects if row["reason"] == "invalid_zip")
    assert bad_pluto["source"] == "pluto"
    assert bad_pluto["row_number"] == "5"
    assert "not-a-zip" in bad_pluto["raw_record"]

    rerun = import_data(
        imported_fixture["pluto"],
        imported_fixture["sales"],
        imported_fixture["database"],
        imported_fixture["rejects"],
    )
    assert rerun == counts


def test_endpoint_features_match_a4_example_and_saved_prediction(imported_fixture):
    example = json.loads(
        (Path(__file__).parents[1] / "reports" / "example_prediction.json").read_text(
            encoding="utf-8"
        )
    )
    response = _client(imported_fixture).post(
        "/predict",
        json={"address": "123-45 Sample St", "sale_date": "2025-04-14"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["bbl"] == "4012340001"
    assert list(result["features"]) == list(FEATURE_NAMES)
    assert result["features"] == example["generated_features"]
    assert result["probability"] == pytest.approx(
        example["predicted_probability"], abs=1e-12
    )
    assert result["predicted_class"] == example["predicted_class"]
    assert result["model_version"] == "queens-a4-1.0.0"
    assert result["pluto_dataset_version"] == "24v2"


@pytest.mark.parametrize(
    ("address", "expected_status", "expected_detail"),
    [
        (
            "999-99 NO SUCH PLACE",
            404,
            {
                "code": "address_not_found",
                "message": "No PLUTO lot matches that address. Check the street number and name.",
            },
        ),
        (
            "125-01 Duplicate Avenue",
            409,
            {
                "code": "ambiguous_address",
                "message": "More than one PLUTO lot matches that address. Provide a more specific address.",
            },
        ),
    ],
)
def test_endpoint_address_errors(imported_fixture, address, expected_status, expected_detail):
    response = _client(imported_fixture).post(
        "/predict", json={"address": address, "sale_date": "2025-04-14"}
    )

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}


def test_endpoint_invalid_date_returns_actionable_422(imported_fixture):
    response = _client(imported_fixture).post(
        "/predict", json={"address": "123-45 Sample St", "sale_date": "2025-02-30"}
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": {
            "code": "invalid_date",
            "message": "sale_date must be a valid ISO-8601 calendar date (YYYY-MM-DD).",
        }
    }
