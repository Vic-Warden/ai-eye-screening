FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

RUN pip install mlflow==3.18.0

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /mlflow \
    && chown appuser /mlflow
USER appuser

EXPOSE 5000

# SQLite for runs and registry, artifacts proxied by the server (clients need no storage credentials)
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--serve-artifacts", \
     "--allowed-hosts", "mlflow,mlflow:*,localhost,localhost:*,127.0.0.1,127.0.0.1:*"]
