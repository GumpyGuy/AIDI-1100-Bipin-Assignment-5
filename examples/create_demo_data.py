"""Generate small synthetic CSVs for an end-to-end A5 demonstration."""

from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
from pathlib import Path


def create_demo_data(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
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
    with (output / "pluto_24v2.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=pluto_rows[0].keys())
        writer.writeheader()
        writer.writerows(pluto_rows)

    fields = (
        "block",
        "lot",
        "building_class_category",
        "sale_price",
        "sale_date",
    )
    start = date(2024, 4, 15)
    with (output / "sales.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(69):
            writer.writerow(
                {
                    "block": "1234",
                    "lot": "1",
                    "building_class_category": "01 ONE FAMILY DWELLINGS",
                    "sale_price": 100000 + index,
                    "sale_date": (start + timedelta(days=index)).isoformat(),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    create_demo_data(parser.parse_args().output)


if __name__ == "__main__":
    main()
