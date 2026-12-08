"""Predictor custom de KServe para el clasificador de intents.

Carga un modelo MLflow (pyfunc) empaquetado dentro de la imagen y expone el
protocolo V1 de KServe:

    POST /v1/models/support-intent:predict
    {"instances": [{"instruction": "I want to cancel my order"}, "o un string directo"]}

La respuesta incluye la versión del modelo del registry, para poder ver
el reparto de tráfico durante un canary.
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import mlflow
import pandas as pd
from kserve import Model, ModelServer, model_server
from kserve.errors import InvalidInput

log = logging.getLogger("support_intent.predictor")

TEXT_COLUMN = "instruction"


def to_frame(instances: list[Any]) -> pd.DataFrame:
    """Acepta dicts {"instruction": ...} o strings sueltos."""
    if not isinstance(instances, list) or not instances:
        raise InvalidInput("'instances' debe ser una lista no vacía")
    rows = []
    for item in instances:
        if isinstance(item, str):
            rows.append({TEXT_COLUMN: item})
        elif isinstance(item, dict) and isinstance(item.get(TEXT_COLUMN), str):
            rows.append({TEXT_COLUMN: item[TEXT_COLUMN]})
        else:
            raise InvalidInput(f"Cada instancia debe ser un string o {{'{TEXT_COLUMN}': str}}")
    return pd.DataFrame(rows)


class IntentClassifier(Model):
    def __init__(self, name: str, model_dir: str, model_version: str):
        super().__init__(name)
        self.model_dir = model_dir
        self.model_version = model_version
        self.model = None
        self.load()

    def load(self) -> bool:
        self.model = mlflow.pyfunc.load_model(self.model_dir)
        self.ready = True
        log.info("Modelo cargado desde %s (versión %s)", self.model_dir, self.model_version)
        return self.ready

    def predict(self, payload: dict, headers=None, response_headers=None) -> dict:
        frame = to_frame(payload.get("instances") if isinstance(payload, dict) else None)
        preds = self.model.predict(frame)
        return {
            "predictions": [str(p) for p in preds],
            "model_name": self.name,
            "model_version": self.model_version,
        }


def main() -> None:
    parser = argparse.ArgumentParser(parents=[model_server.parser])
    parser.add_argument("--model_dir", default=os.getenv("MODEL_DIR", "/opt/model"))
    args, _ = parser.parse_known_args()

    model = IntentClassifier(
        name=args.model_name,
        model_dir=args.model_dir,
        model_version=os.getenv("MODEL_VERSION", "unknown"),
    )
    ModelServer().start([model])


if __name__ == "__main__":
    main()
