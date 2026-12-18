import pandas as pd

from queens_a4.data import label_sales


def test_label_uses_strictly_prior_sales_and_strictly_above_median():
    rows = [
        {
            "sale_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
            "sale_price": float(index + 1),
            "zip_code": "11375",
        }
        for index in range(20)
    ]
    rows.extend(
        [
            {
                "sale_date": pd.Timestamp("2025-01-01"),
                "sale_price": 10.5,
                "zip_code": "11375",
            },
            {
                "sale_date": pd.Timestamp("2025-01-01"),
                "sale_price": 1000.0,
                "zip_code": "11375",
            },
        ]
    )

    labeled = label_sales(pd.DataFrame(rows))

    assert labeled.iloc[-2]["comparison_count"] == 20
    assert labeled.iloc[-2]["label"] == 0
    assert labeled.iloc[-1]["comparison_count"] == 20
    assert labeled.iloc[-1]["label"] == 1


def test_label_excludes_transactions_with_fewer_than_twenty_comparisons():
    rows = [
        {
            "sale_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
            "sale_price": float(index + 1),
            "zip_code": "11375",
        }
        for index in range(19)
    ]
    rows.append(
        {
            "sale_date": pd.Timestamp("2025-01-01"),
            "sale_price": 100.0,
            "zip_code": "11375",
        }
    )

    labeled = label_sales(pd.DataFrame(rows))

    assert pd.isna(labeled.iloc[-1]["label"])
    assert labeled.iloc[-1]["comparison_count"] == 19
