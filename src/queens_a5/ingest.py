"""Validated, rerunnable import of PLUTO lots and eligible sale history."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = ROOT / "data" / "processed" / "a5.sqlite"
DEFAULT_REJECTS = ROOT / "data" / "processed" / "rejects.csv"
PLUTO_VERSION = "24v2"


def _column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def normalize_address(value: Any) -> str:
    """Normalize common punctuation and street suffix variants, without fuzzy matching."""
    if value is None:
        return ""
    text = re.sub(r"[^A-Z0-9#-]+", " ", str(value).upper())
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    suffixes = {
        "AVENUE": "AVE",
        "BOULEVARD": "BLVD",
        "CIRCLE": "CIR",
        "COURT": "CT",
        "DRIVE": "DR",
        "HIGHWAY": "HWY",
        "LANE": "LN",
        "PARKWAY": "PKWY",
        "PLACE": "PL",
        "ROAD": "RD",
        "STREET": "ST",
        "TERRACE": "TER",
    }
    if tokens:
        tokens[-1] = suffixes.get(tokens[-1], tokens[-1])
    return " ".join(tokens)


def _number(value: Any, *, integer: bool = False) -> int | float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("not_numeric") from None
    if not math.isfinite(number):
        raise ValueError("not_finite")
    if integer:
        if not number.is_integer():
            raise ValueError("not_integer")
        return int(number)
    return number


def _bbl(
    value: Any = None, *, borough: Any = None, block: Any = None, lot: Any = None
) -> str:
    if value is not None and str(value).strip():
        raw = str(value).strip()
        if re.fullmatch(r"\d+\.0+", raw):
            raw = raw.split(".", maxsplit=1)[0]
        if re.fullmatch(r"\d{1,1}-\d{1,5}-\d{1,4}", raw):
            borough_part, block_part, lot_part = raw.split("-")
            raw = f"{int(borough_part)}{int(block_part):05d}{int(lot_part):04d}"
        elif raw.isdigit() and len(raw) <= 10:
            raw = raw.zfill(10)
    else:
        borough_text = str(borough or "").strip().upper()
        borough_code = "4" if borough_text in {"QN", "QUEENS"} else borough_text
        b, l = _number(block, integer=True), _number(lot, integer=True)
        if b is None or l is None:
            raise ValueError("invalid_bbl")
        raw = f"{borough_code}{int(b):05d}{int(l):04d}"
    if not re.fullmatch(r"4\d{9}", raw):
        raise ValueError("invalid_bbl")
    return raw


def _zip(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d{1,5}\.0", text):
        text = text[:-2]
    if text.isdigit() and len(text) <= 5:
        text = text.zfill(5)
    if not re.fullmatch(r"\d{5}", text):
        raise ValueError("invalid_zip")
    return text


def _read_rows(path: Path, *, sales: bool) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path, header=6 if sales else 0, dtype=object)
        for row in frame.to_dict(orient="records"):
            yield {
                _column(key): value for key, value in row.items()
            }
        return
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")
        for row in reader:
            yield {_column(key): value for key, value in row.items()}


def _value(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        key = _column(name)
        if key in row:
            return row[key]
    return None


def _reason(callable_: Any) -> tuple[Any, str | None]:
    try:
        return callable_(), None
    except ValueError as exc:
        return None, str(exc)


def _clean_pluto(
    path: Path,
) -> tuple[list[tuple[Any, ...]], list[tuple[str, int, str, str]]]:
    rows = iter(_read_rows(path, sales=False))
    first_row = next(rows, None)
    if first_row is None:
        return [], []
    columns = set(first_row)
    if not (
        {"bbl"} <= columns
        or {"borocode", "block", "lot"} <= columns
        or {"borough", "block", "lot"} <= columns
    ):
        raise ValueError(
            f"{path} requires BBL or borough/borough-code, block, and lot columns"
        )
    if not ({"zipcode"} <= columns or {"zip_code"} <= columns or {"zip"} <= columns):
        raise ValueError(f"{path} is missing the required PLUTO ZIP column")
    if not {"address", "version"} <= columns:
        raise ValueError(f"{path} requires address and version columns")

    accepted_by_bbl: dict[str, tuple[tuple[Any, ...], int]] = {}
    rejected: list[tuple[str, int, str, str]] = []
    duplicate_bbls: set[str] = set()
    all_rows = itertools.chain((first_row,), rows)
    for row_number, row in enumerate(all_rows, start=2):
        borough = str(_value(row, "borocode", "borough") or "").strip().upper()
        if borough:
            if borough not in {"4", "QN", "QUEENS"}:
                continue
        else:
            lot_bbl = str(_value(row, "bbl") or "").strip()
            if not lot_bbl.startswith("4"):
                continue
        try:
            version = str(_value(row, "version") or "").strip()
            if version != PLUTO_VERSION:
                raise ValueError("pluto_version_not_24v2")
            bbl = _bbl(
                _value(row, "bbl"),
                borough=_value(row, "borocode", "borough"),
                block=_value(row, "block"),
                lot=_value(row, "lot"),
            )
            address = normalize_address(_value(row, "address"))
            if not address:
                raise ValueError("missing_address")
            zipcode = _zip(_value(row, "zipcode", "zip_code", "zip"))
            measurements: list[int | float | None] = []
            for key, integer in (
                ("yearbuilt", True),
                ("lotarea", False),
                ("bldgarea", False),
                ("unitsres", False),
                ("numfloors", False),
            ):
                number = _number(_value(row, key), integer=integer)
                if number is not None and number < 0:
                    raise ValueError(f"negative_{key}")
                measurements.append(number)
            lot = (bbl, address, zipcode, *measurements)
            if bbl in duplicate_bbls:
                rejected.append(
                    (
                        "pluto",
                        row_number,
                        "duplicate_bbl",
                        json.dumps(row, default=str, sort_keys=True),
                    )
                )
                continue
            if bbl in accepted_by_bbl:
                first_lot, first_row_number = accepted_by_bbl.pop(bbl)
                duplicate_bbls.add(bbl)
                rejected.extend(
                    (
                        (
                            "pluto",
                            first_row_number,
                            "duplicate_bbl",
                            json.dumps(
                                {
                                    "bbl": first_lot[0],
                                    "address": first_lot[1],
                                    "zipcode": first_lot[2],
                                },
                                sort_keys=True,
                            ),
                        ),
                        (
                            "pluto",
                            row_number,
                            "duplicate_bbl",
                            json.dumps(row, default=str, sort_keys=True),
                        ),
                    )
                )
                continue
            accepted_by_bbl[bbl] = (lot, row_number)
        except ValueError as exc:
            rejected.append(
                ("pluto", row_number, str(exc), json.dumps(row, default=str, sort_keys=True))
            )
    return [entry[0] for entry in accepted_by_bbl.values()], rejected


def _parse_sale_date(value: Any) -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError("invalid_sale_date")
    return parsed.date().isoformat()


def _clean_sales(
    path: Path,
    lots: list[tuple[Any, ...]],
    seen_transactions: set[tuple[str, str, float]] | None = None,
) -> tuple[list[tuple[Any, ...]], list[tuple[str, int, str, str]]]:
    rows = iter(_read_rows(path, sales=True))
    first_row = next(rows, None)
    if first_row is None:
        return [], []
    columns = set(first_row)
    if not {"buildingclasscategory", "saleprice", "saledate"} <= columns:
        raise ValueError(
            f"{path} requires building_class_category, sale_price, and sale_date columns"
        )
    if not ({"bbl"} <= columns or {"block", "lot"} <= columns):
        raise ValueError(f"{path} requires BBL or block and lot columns")
    valid_lots = {lot[0]: lot for lot in lots}
    accepted: list[tuple[Any, ...]] = []
    rejected: list[tuple[str, int, str, str]] = []
    seen = seen_transactions if seen_transactions is not None else set()
    all_rows = itertools.chain((first_row,), rows)
    for row_number, row in enumerate(
        all_rows, start=8 if path.suffix.lower() in {".xlsx", ".xls"} else 2
    ):
        raw = json.dumps(row, default=str, sort_keys=True)
        try:
            category_value = str(_value(row, "building_class_category") or "")
            category_match = re.match(r"\s*(\d{2})", category_value)
            if category_match is None or category_match.group(1) not in {"01", "02", "03"}:
                raise ValueError("ineligible_building_class")
            price = _number(_value(row, "sale_price"))
            if price is None or price < 10000:
                raise ValueError("sale_price_below_10000")
            sale_date = _parse_sale_date(_value(row, "sale_date"))
            bbl = _bbl(
                _value(row, "bbl"),
                borough=_value(row, "borocode", "borough") or "4",
                block=_value(row, "block"),
                lot=_value(row, "lot"),
            )
            lot = valid_lots.get(bbl)
            if lot is None:
                raise ValueError("no_matching_pluto_bbl")
            unique_key = (bbl, sale_date, float(price))
            if unique_key in seen:
                raise ValueError("duplicate_transaction")
            seen.add(unique_key)
            accepted.append((bbl, lot[2], sale_date, float(price)))
        except ValueError as exc:
            rejected.append(("sales", row_number, str(exc), raw))
    return accepted, rejected


def _connect(database: Path) -> sqlite3.Connection:
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS lots (
            bbl TEXT PRIMARY KEY CHECK(length(bbl) = 10),
            address_norm TEXT NOT NULL,
            zip_code TEXT NOT NULL CHECK(length(zip_code) = 5),
            yearbuilt INTEGER,
            lotarea REAL CHECK(lotarea IS NULL OR lotarea >= 0),
            bldgarea REAL CHECK(bldgarea IS NULL OR bldgarea >= 0),
            unitsres REAL CHECK(unitsres IS NULL OR unitsres >= 0),
            numfloors REAL CHECK(numfloors IS NULL OR numfloors >= 0)
        );
        CREATE INDEX IF NOT EXISTS idx_lots_address ON lots(address_norm);
        CREATE TABLE IF NOT EXISTS sales (
            bbl TEXT NOT NULL REFERENCES lots(bbl),
            zip_code TEXT NOT NULL CHECK(length(zip_code) = 5),
            sale_date TEXT NOT NULL,
            sale_price REAL NOT NULL CHECK(sale_price >= 10000),
            UNIQUE(bbl, sale_date, sale_price)
        );
        CREATE INDEX IF NOT EXISTS idx_sales_zip_date ON sales(zip_code, sale_date);
        """
    )
    return connection


def _write_rejects(path: Path, rejected: Iterable[tuple[str, int, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "row_number", "reason", "raw_record"))
        writer.writerows(rejected)
    temporary.replace(path)


def import_data(
    pluto_path: Path,
    sales_paths: Path | list[Path],
    database_path: Path = DEFAULT_DATABASE,
    rejects_path: Path = DEFAULT_REJECTS,
) -> dict[str, int]:
    """Validate sources, atomically replace imported rows, and write all row rejects."""
    lots, rejects = _clean_pluto(pluto_path)
    if isinstance(sales_paths, Path):
        sales_paths = [sales_paths]
    sales: list[tuple[Any, ...]] = []
    seen_transactions: set[tuple[str, str, float]] = set()
    for sales_path in sales_paths:
        source_sales, sales_rejects = _clean_sales(
            sales_path, lots, seen_transactions
        )
        sales.extend(source_sales)
        rejects.extend(sales_rejects)
    if not lots or not sales:
        _write_rejects(rejects_path, rejects)
        raise ValueError(
            "Import would contain no accepted PLUTO lots or no eligible matched sales; "
            "existing database was left unchanged."
        )
    connection = _connect(database_path)
    try:
        with connection:
            connection.execute("DELETE FROM sales")
            connection.execute("DELETE FROM lots")
            connection.executemany(
                """INSERT INTO lots
                (bbl, address_norm, zip_code, yearbuilt, lotarea, bldgarea, unitsres, numfloors)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                lots,
            )
            connection.executemany(
                "INSERT INTO sales (bbl, zip_code, sale_date, sale_price) VALUES (?, ?, ?, ?)",
                sales,
            )
    finally:
        connection.close()
    _write_rejects(rejects_path, rejects)
    return {
        "lots_loaded": len(lots),
        "sales_loaded": len(sales),
        "records_rejected": len(rejects),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pluto", type=Path, required=True, help="PLUTO 24v2 CSV")
    parser.add_argument(
        "--sales",
        type=Path,
        nargs="+",
        required=True,
        help="One or more A4 sales CSVs/workbooks (for example 2024 and 2025)",
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--rejects", type=Path, default=DEFAULT_REJECTS)
    args = parser.parse_args()
    summary = import_data(args.pluto, args.sales, args.database, args.rejects)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
