"""Standalone generation of the five A3-approved model features."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any, Mapping

FEATURE_NAMES = (
    "age_at_sale",
    "zip_historic_vol",
    "bldg_density_ratio",
    "sale_season",
    "units_per_floor",
)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sale_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError as exc:
            raise ValueError("sale_date must be a date or ISO-8601 date string") from exc
    raise ValueError("sale_date must be a date or ISO-8601 date string")


def generate_features(raw_property: Mapping[str, Any]) -> dict[str, float | int | None]:
    """Generate approved features from property fields and historical ZIP volume.

    Required keys are ``sale_date`` and ``zip_historic_vol``. Missing or
    unusable property measurements are represented as ``None`` for the
    training preprocessor to impute.
    """
    if "sale_date" not in raw_property:
        raise ValueError("raw_property must include sale_date")
    if "zip_historic_vol" not in raw_property:
        raise ValueError("raw_property must include zip_historic_vol")

    sale_date = _sale_date(raw_property["sale_date"])
    year_built = _number(raw_property.get("yearbuilt"))
    lot_area = _number(raw_property.get("lotarea"))
    building_area = _number(raw_property.get("bldgarea"))
    residential_units = _number(raw_property.get("unitsres"))
    number_of_floors = _number(raw_property.get("numfloors"))
    historic_volume = _number(raw_property["zip_historic_vol"])

    age = None
    if year_built is not None and year_built > 0:
        age = sale_date.year - int(year_built)

    density_ratio = None
    if building_area is not None and lot_area is not None and lot_area > 0:
        density_ratio = building_area / lot_area

    units_per_floor = None
    if (
        residential_units is not None
        and number_of_floors is not None
        and number_of_floors > 0
    ):
        units_per_floor = residential_units / number_of_floors

    return {
        "age_at_sale": age,
        "zip_historic_vol": (
            int(historic_volume) if historic_volume is not None else None
        ),
        "bldg_density_ratio": density_ratio,
        "sale_season": (sale_date.month - 1) // 3 + 1,
        "units_per_floor": units_per_floor,
    }
