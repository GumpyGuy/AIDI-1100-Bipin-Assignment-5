FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    A5_MODEL_PATH=/app/artifacts/selected_model.joblib \
    A5_METADATA_PATH=/app/artifacts/model_metadata.json \
    A5_DATABASE_PATH=/app/data/processed/a5.sqlite

WORKDIR /app
COPY pyproject.toml requirements-lock.txt README.md ./
COPY src ./src
COPY artifacts/selected_model.joblib artifacts/model_metadata.json ./artifacts/
RUN python -m pip install --no-cache-dir -r requirements-lock.txt
RUN mkdir -p /app/data/processed

EXPOSE 8000
CMD ["uvicorn", "queens_a5.api:app", "--host", "0.0.0.0", "--port", "8000"]
