# Imagen del predictor: una imagen inmutable por versión del modelo.
# El contexto de build es serving/, con el modelo exportado en serving/build/model
# (lo genera `make serve-build` desde el MLflow Model Registry).
FROM python:3.12-slim

ARG KSERVE_VERSION=0.21.0
ARG MLFLOW_VERSION=3.18.0
ARG MODEL_VERSION=unknown

# Mismas versiones de scikit-learn/skops con las que se entrenó el modelo
# (salen del requirements.txt que MLflow guarda junto al modelo).
COPY build/model/requirements.txt /tmp/model-requirements.txt
RUN grep -iE '^(scikit-learn|skops|cloudpickle)==' /tmp/model-requirements.txt > /tmp/pins.txt \
 && pip install --no-cache-dir -r /tmp/pins.txt \
      "kserve==${KSERVE_VERSION}" \
      "mlflow-skinny==${MLFLOW_VERSION}" \
 && useradd --create-home --uid 1000 predictor

COPY --chown=predictor:predictor build/model /opt/model
COPY --chown=predictor:predictor predictor/server.py /app/server.py

ENV MODEL_DIR=/opt/model \
    MODEL_VERSION=${MODEL_VERSION} \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONUNBUFFERED=1

LABEL org.opencontainers.image.title="support-intent-predictor" \
      ai.mlops.model.name="support-intent" \
      ai.mlops.model.version="${MODEL_VERSION}"

USER predictor
WORKDIR /app
EXPOSE 8080
ENTRYPOINT ["python", "/app/server.py"]
CMD ["--model_name", "support-intent", "--http_port", "8080"]
