import pandas as pd
import pytest

from queens_a4.training import temporal_folds


def test_temporal_folds_validate_only_april_to_june_2025():
    frame = pd.DataFrame(
        {
            "sale_date": pd.to_datetime(
                [
                    "2025-01-15",
                    "2025-03-15",
                    "2025-04-15",
                    "2025-05-15",
                    "2025-06-15",
                ]
            )
        }
    )

    folds = temporal_folds(frame)

    assert [fold.validation_month for fold in folds] == [4, 5, 6]
    first_fold = folds[0]
    assert frame.iloc[first_fold.train_index]["sale_date"].max() < pd.Timestamp("2025-04-01")


def test_temporal_folds_reject_rows_outside_the_2025_development_period():
    frame = pd.DataFrame(
        {
            "sale_date": pd.to_datetime(
                ["2024-12-01", "2025-01-15", "2025-03-15", "2025-04-15", "2025-05-15", "2025-06-15"]
            )
        }
    )

    with pytest.raises(ValueError, match="January-June 2025"):
        temporal_folds(frame)
