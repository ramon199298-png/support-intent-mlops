FROM python:3.12-slim

ARG MLFLOW_VERSION=3.18.0

# psycopg (v3) para Postgres; boto3 queda listo para cuando los artefactos vayan a S3.
RUN pip install --no-cache-dir \
      "mlflow==${MLFLOW_VERSION}" \
      "psycopg[binary]" \
      boto3 \
      prometheus-flask-exporter \
 && useradd --create-home --uid 1000 mlflow \
 && mkdir -p /mlartifacts /metrics \
 && chown -R mlflow:mlflow /mlartifacts /metrics

USER mlflow
WORKDIR /home/mlflow
EXPOSE 5000
