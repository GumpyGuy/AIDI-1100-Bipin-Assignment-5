# AIDI-1100 Assignment 5

Queens residential-sale classifier and address-based A5 inference service.
The [A5 spec](A5.md) and [A4 hand-off report](reports/A4.md) document the
decisions and model; course source datasets are intentionally not included.

## Setup

Use Python 3.11 on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
```

Place the unmodified source files in `data\raw\`:

- `2024_queens.xlsx`
- `2025_queens.xlsx`
- `pluto_24v2.csv`

Raw data is ignored by Git. Keep the official PLUTO 24v2 release and its
provenance with the local input files.

## Run

```powershell
.\.venv\Scripts\python -m queens_a4.pipeline `
  --sales-2024 data\raw\2024_queens.xlsx `
  --sales-2025 data\raw\2025_queens.xlsx `
  --pluto data\raw\pluto_24v2.csv
```

The pipeline writes acceptance checks, experiments, the selected model and
metadata under `artifacts\`, plus `reports\A4.md` and an inference example.
The six-month 2025 holdout is evaluated only after selection from January-June
cross-validation. ROC-AUC is the approved selection metric; average precision
and the precision-recall curve are also reported.

## Verify

```powershell
.\.venv\Scripts\python -m pytest
```

The five model inputs are fixed in `queens_a4.features.FEATURE_NAMES`; the
feature generator does not accept or derive sale price.

## A5 inference service

Import the PLUTO 24v2 CSV and both A4 sales workbooks (or normalized sales
CSVs). Imports replace the SQLite snapshot transactionally; rejected rows are
written to the rejects CSV and are excluded from inference history.

```powershell
.\.venv\Scripts\queens-a5-import.exe `
  --pluto data\raw\pluto_24v2.csv `
  --sales data\raw\2024_queens.xlsx data\raw\2025_queens.xlsx
.\.venv\Scripts\python -m uvicorn queens_a5.api:app --host 0.0.0.0 --port 8000
```

For a local request from PowerShell:

```powershell
$body = @{ address = "123-45 Sample St"; sale_date = "2025-04-14" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType "application/json" -Body $body
```

For an end-to-end demo without the course's local raw files, generate a small
synthetic dataset (including an invalid ZIP that lands in the rejects file),
then import it:

```powershell
.\.venv\Scripts\python examples\create_demo_data.py
.\.venv\Scripts\queens-a5-import.exe `
  --pluto data\demo\pluto_24v2.csv --sales data\demo\sales.csv
```

Docker bundles the saved A4 model and metadata, and mounts the imported SQLite
database from the host:

```powershell
docker build -t queens-a5 .
docker run --rm -p 8000:8000 `
  -v "${PWD}\data\processed:/app/data/processed" queens-a5
```

`POST /predict` accepts `{"address":"123-45 Sample St","sale_date":"2025-04-14"}`.
The address matcher is case-insensitive, normalizes common street suffixes and
punctuation, and intentionally does not fuzzy-match or resolve apartment/unit
numbers. Run `pytest` to verify import rejects, rerun behavior, A4 feature
parity, and endpoint response contracts. See [A5.md](A5.md) for the spec and
exact acceptance responses.
