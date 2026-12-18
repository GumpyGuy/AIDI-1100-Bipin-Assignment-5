import csv
import json
import sqlite3
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from queens_a4.features import FEATURE_NAMES
from queens_a5.api import DEFAULT_METADATA, DEFAULT_MODEL, create_app
from queens_a5.ingest import import_data

ROOT = Path(__file__).parents[1]
RAW = ROOT / "data" / "raw"
PLUTO = RAW / "pluto_24v2.csv"
SALES = [RAW / "2024_queens.xlsx", RAW / "2025_queens.xlsx"]


@pytest.fixture(scope="session")
def imported_course_data(tmp_path_factory):
    sources = [PLUTO, *SALES]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        pytest.skip(
            "Course source files are required for A5 integration tests; missing: "
            + ", ".join(missing)
        )

    database = tmp_path_factory.mktemp("a5-course-data") / "a5.sqlite"
    rejects = database.with_name("rejects.csv")
    summary = import_data(PLUTO, SALES, database, rejects)
    return {"database": database, "rejects": rejects, "summary": summary}


def _client(imported_course_data):
    model = joblib.load(DEFAULT_MODEL)
    app = create_app(
        metadata_path=DEFAULT_METADATA,
        database_path=imported_course_data["database"],
        model=model,
    )
    return TestClient(app)


def _a4_example_lot(imported_course_data):
    example = json.loads(
        (ROOT / "reports" / "example_prediction.json").read_text(encoding="utf-8")
    )
    raw = example["raw_property_input"]
    sale_date = date.fromisoformat(raw["sale_date"])
    window_start = (pd.Timestamp(sale_date) - pd.DateOffset(months=12)).date().isoformat()
    with sqlite3.connect(imported_course_data["database"]) as connection:
        candidates = connection.execute(
            """SELECT bbl, address_norm, zip_code
               FROM lots
               WHERE yearbuilt = ? AND lotarea = ? AND bldgarea = ?
                 AND unitsres = ? AND numfloors = ?
               ORDER BY address_norm, bbl""",
            (
                int(raw["yearbuilt"]),
                raw["lotarea"],
                raw["bldgarea"],
                raw["unitsres"],
                raw["numfloors"],
            ),
        ).fetchall()
        for bbl, address, zip_code in candidates:
            history_count = connection.execute(
                """SELECT COUNT(*) FROM sales
                   WHERE zip_code = ? AND sale_date >= ? AND sale_date < ?""",
                (zip_code, window_start, sale_date.isoformat()),
            ).fetchone()[0]
            address_count = connection.execute(
                "SELECT COUNT(*) FROM lots WHERE address_norm = ?", (address,)
            ).fetchone()[0]
            if history_count == raw["zip_historic_vol"] and address_count == 1:
                return example, bbl, address
    pytest.fail("The A4 example features did not match a unique lot in the course data")


def test_course_import_rejects_bad_records_and_reruns_without_duplicates(
    imported_course_data,
):
    summary = imported_course_data["summary"]
    assert summary["lots_loaded"] > 0
    assert summary["sales_loaded"] > 0

    with imported_course_data["rejects"].open(
        encoding="utf-8", newline=""
    ) as stream:
        rejects = list(csv.DictReader(stream))
    invalid_zip = next(
        (
            row
            for row in rejects
            if row["source"] == "pluto" and row["reason"] == "invalid_zip"
        ),
        None,
    )
    assert invalid_zip is not None
    assert invalid_zip["row_number"] == "5113"
    assert '"zipcode": ""' in invalid_zip["raw_record"]

    rerun = import_data(
        PLUTO,
        SALES,
        imported_course_data["database"],
        imported_course_data["rejects"],
    )
    assert rerun == summary
    with sqlite3.connect(imported_course_data["database"]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM lots").fetchone()[0] == summary[
            "lots_loaded"
        ]
        assert connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == summary[
            "sales_loaded"
        ]


def test_endpoint_matches_a4_example_using_course_lot_and_sales(imported_course_data):
    example, bbl, address = _a4_example_lot(imported_course_data)
    response = _client(imported_course_data).post(
        "/predict",
        json={
            "address": address,
            "sale_date": example["raw_property_input"]["sale_date"],
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["bbl"] == bbl
    assert list(result["features"]) == list(FEATURE_NAMES)
    assert result["features"] == example["generated_features"]
    assert result["probability"] == pytest.approx(
        example["predicted_probability"], abs=1e-12
    )
    assert result["predicted_class"] == example["predicted_class"]
    assert result["model_version"] == "queens-a4-1.0.0"
    assert result["pluto_dataset_version"] == "24v2"


def test_endpoint_reports_not_found_for_unknown_course_address(imported_course_data):
    response = _client(imported_course_data).post(
        "/predict",
        json={"address": "999-99 NO SUCH PLACE", "sale_date": "2025-04-14"},
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": {
            "code": "address_not_found",
            "message": "No PLUTO lot matches that address. Check the street number and name.",
        }
    }


def test_endpoint_reports_ambiguous_real_course_address(imported_course_data):
    with sqlite3.connect(imported_course_data["database"]) as connection:
        row = connection.execute(
            """SELECT address_norm FROM lots
               WHERE address_norm <> ''
               GROUP BY address_norm HAVING COUNT(*) > 1
               ORDER BY address_norm LIMIT 1"""
        ).fetchone()
    assert row is not None

    response = _client(imported_course_data).post(
        "/predict", json={"address": row[0], "sale_date": "2025-04-14"}
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": {
            "code": "ambiguous_address",
            "message": "More than one PLUTO lot matches that address. Provide a more specific address.",
        }
    }


def test_endpoint_rejects_invalid_date(imported_course_data):
    response = _client(imported_course_data).post(
        "/predict",
        json={"address": "19-18 81 ST", "sale_date": "2025-02-30"},
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": {
            "code": "invalid_date",
            "message": "sale_date must be a valid ISO-8601 calendar date (YYYY-MM-DD).",
        }
    }
