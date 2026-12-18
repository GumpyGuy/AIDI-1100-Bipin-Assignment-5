from datetime import date

import pytest

from queens_a4.features import FEATURE_NAMES, generate_features


def test_generate_features_returns_only_the_approved_ordered_features():
    features = generate_features(
        {
            "sale_date": "2025-10-15",
            "yearbuilt": 1940,
            "lotarea": 3000,
            "bldgarea": 2200,
            "unitsres": 1,
            "numfloors": 2,
            "zip_historic_vol": 24,
            "sale_price": 999999,
        }
    )

    assert tuple(features) == FEATURE_NAMES
    assert features == {
        "age_at_sale": 85,
        "zip_historic_vol": 24,
        "bldg_density_ratio": pytest.approx(2200 / 3000),
        "sale_season": 4,
        "units_per_floor": 0.5,
    }


def test_generate_features_handles_invalid_denominators_as_missing():
    features = generate_features(
        {
            "sale_date": date(2025, 1, 1),
            "yearbuilt": None,
            "lotarea": 0,
            "bldgarea": 100,
            "unitsres": 2,
            "numfloors": 0,
            "zip_historic_vol": 20,
        }
    )

    assert features["age_at_sale"] is None
    assert features["bldg_density_ratio"] is None
    assert features["units_per_floor"] is None
    assert features["sale_season"] == 1


def test_generate_features_requires_sale_date_and_historical_volume():
    with pytest.raises(ValueError, match="sale_date"):
        generate_features({"zip_historic_vol": 20})
    with pytest.raises(ValueError, match="zip_historic_vol"):
        generate_features({"sale_date": "2025-02-01"})
