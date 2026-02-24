FROM python:3.11-slim

WORKDIR /app

# Layer 1: dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Layer 2: source and model artifacts
COPY src/ ./src/
COPY experiments/ ./experiments/

ENV MLFLOW_TRACKING_URI=/app/experiments/mlruns

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

ENTRYPOINT ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
