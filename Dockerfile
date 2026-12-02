# ==========================================================
# PrognosX — API image (Phase 13)
#   docker build -t prognosx-api .
#   docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" prognosx-api
# Models are NOT baked in (they are trained on your data); mount ./models.
# ==========================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROGNOSX_MODELS_DIR=/app/models \
    LOG_DIR=/tmp/logs

# libgomp1: OpenMP runtime needed by XGBoost / LightGBM / scikit-survival
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --upgrade pip && pip install -r requirements-api.txt

COPY src ./src
RUN useradd --create-home --uid 1000 prognosx \
    && mkdir -p /app/models /tmp/logs && chown -R prognosx /app /tmp/logs
USER prognosx

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
