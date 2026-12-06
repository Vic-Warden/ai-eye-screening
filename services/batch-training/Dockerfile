# Image for the daily statistics job only.
# Model training runs on the host (Apple Silicon GPU is not available inside Docker on macOS).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install "psycopg[binary]==3.2.3"

COPY daily_stats.py .

RUN useradd --create-home --uid 1000 appuser
USER appuser

CMD ["python", "daily_stats.py"]
