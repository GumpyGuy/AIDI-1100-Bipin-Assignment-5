"""FastAPI prediction endpoint backed by imported PLUTO and sales data."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from queens_a4.features import FEATURE_NAMES, generate_features

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "artifacts" / "selected_model.joblib"
DEFAULT_METADATA = ROOT / "artifacts" / "model_metadata.json"
DEFAULT_DATABASE = ROOT / "data" / "processed" / "a5.sqlite"


class PredictionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    address: str = Field(min_length=3, max_length=200)
    sale_date: date

    @field_validator("address")
    @classmethod
    def address_is_not_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("address must not be blank")
        return value


def _metadata(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot load model metadata from {path}: {exc}") from exc
    if metadata.get("feature_names") != list(FEATURE_NAMES):
        raise RuntimeError("Model metadata feature order does not match the A4 feature contract")
    if metadata.get("pluto_dataset_version") != "24v2":
        raise RuntimeError("Model metadata does not identify PLUTO 24v2")
    threshold = metadata.get("classification_threshold")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise RuntimeError("Model metadata has an invalid classification threshold")
    if not metadata.get("model_version"):
        raise RuntimeError("Model metadata is missing model_version")
    return metadata


def _months_before(value: date, months: int) -> date:
    month_index = value.year * 12 + value.month - 1 - months
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    import calendar

    return date(year, month, min(value.day, calendar.monthrange(year, month)[1]))


class InferenceService:
    def __init__(
        self,
        model: Any,
        metadata: dict[str, Any],
        database_path: Path,
    ) -> None:
        self.model = model
        self.metadata = metadata
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        if not self.database_path.is_file():
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "data_unavailable",
                    "message": "Imported PLUTO and sales data are unavailable; run the A5 import first.",
                },
            )
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def predict(self, request: PredictionRequest) -> dict[str, Any]:
        from queens_a5.ingest import normalize_address

        normalized = normalize_address(request.address)
        with closing(self._connect()) as connection:
            lots = connection.execute(
                """SELECT bbl, address_norm, zip_code, yearbuilt, lotarea, bldgarea,
                          unitsres, numfloors
                   FROM lots WHERE address_norm = ? ORDER BY bbl""",
                (normalized,),
            ).fetchall()
            if not lots:
                raise HTTPException(
                    status_code=404,
                    detail={
                        "code": "address_not_found",
                        "message": "No PLUTO lot matches that address. Check the street number and name.",
                    },
                )
            if len(lots) > 1:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "ambiguous_address",
                        "message": "More than one PLUTO lot matches that address. Provide a more specific address.",
                    },
                )
            lot = lots[0]
            start_date = _months_before(request.sale_date, 12)
            count = connection.execute(
                """SELECT COUNT(*) FROM sales
                   WHERE zip_code = ? AND sale_date >= ? AND sale_date < ?""",
                (lot["zip_code"], start_date.isoformat(), request.sale_date.isoformat()),
            ).fetchone()[0]

        raw_property = {
            "sale_date": request.sale_date,
            "yearbuilt": lot["yearbuilt"],
            "lotarea": lot["lotarea"],
            "bldgarea": lot["bldgarea"],
            "unitsres": lot["unitsres"],
            "numfloors": lot["numfloors"],
            "zip_historic_vol": int(count),
        }
        features = generate_features(raw_property)
        matrix = pd.DataFrame([features], columns=FEATURE_NAMES)
        try:
            probability = float(self.model.predict_proba(matrix)[0, 1])
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Saved model could not produce a class-1 probability: {exc}") from exc
        if not 0 <= probability <= 1:
            raise RuntimeError(f"Saved model returned invalid probability {probability}")
        threshold = float(self.metadata["classification_threshold"])
        return {
            "address": request.address,
            "sale_date": request.sale_date.isoformat(),
            "bbl": lot["bbl"],
            "probability": probability,
            "predicted_class": int(probability >= threshold),
            "model_version": self.metadata["model_version"],
            "pluto_dataset_version": self.metadata["pluto_dataset_version"],
            "threshold": threshold,
            "features": features,
        }


def create_app(
    model_path: Path = DEFAULT_MODEL,
    metadata_path: Path = DEFAULT_METADATA,
    database_path: Path = DEFAULT_DATABASE,
    *,
    model: Any = None,
) -> FastAPI:
    metadata = _metadata(metadata_path)
    if model is None:
        try:
            model = joblib.load(model_path)
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeError(f"Cannot load saved model from {model_path}: {exc}") from exc
    service = InferenceService(model, metadata, database_path)
    app = FastAPI(title="Queens Property Sale Classifier", version="1.0.0")
    app.state.inference_service = service

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Any, exc: RequestValidationError
    ) -> JSONResponse:
        date_error = any("sale_date" in error.get("loc", ()) for error in exc.errors())
        if date_error:
            detail = {
                "code": "invalid_date",
                "message": "sale_date must be a valid ISO-8601 calendar date (YYYY-MM-DD).",
            }
        else:
            detail = {
                "code": "invalid_request",
                "message": "Provide a non-empty address and a valid sale_date.",
            }
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.post("/predict")
    def predict(request: PredictionRequest) -> dict[str, Any]:
        return service.predict(request)

    return app


app = create_app(
    model_path=Path(os.getenv("A5_MODEL_PATH", str(DEFAULT_MODEL))),
    metadata_path=Path(os.getenv("A5_METADATA_PATH", str(DEFAULT_METADATA))),
    database_path=Path(os.getenv("A5_DATABASE_PATH", str(DEFAULT_DATABASE))),
)
