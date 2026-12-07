"""Entrena el clasificador de intents, lo registra en MLflow y lo promueve.

Uso:
    python -m support_intent.train --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402

from support_intent.config import TrainConfig, load_config  # noqa: E402
from support_intent.data import DatasetSplit, load_and_split  # noqa: E402
from support_intent.registry import promote  # noqa: E402

log = logging.getLogger("support_intent.train")


def build_pipeline(cfg: TrainConfig) -> Pipeline:
    tfidf_params = dict(cfg.model.tfidf)
    if "ngram_range" in tfidf_params:
        tfidf_params["ngram_range"] = tuple(tfidf_params["ngram_range"])

    # El ColumnTransformer hace que el modelo reciba un DataFrame con la columna
    # de texto: es el formato que usan MLflow serving y KServe (dataframe_records).
    features = ColumnTransformer([("tfidf", TfidfVectorizer(**tfidf_params), cfg.data.text_column)])
    clf = LogisticRegression(**cfg.model.logreg)
    return Pipeline([("features", features), ("clf", clf)])


def evaluate(model: Pipeline, split: DatasetSplit, cfg: TrainConfig) -> tuple[dict, dict]:
    X_test = split.test[[cfg.data.text_column]]
    y_test = split.test[cfg.data.label_column]
    y_pred = model.predict(X_test)

    metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
        "test_f1_weighted": f1_score(y_test, y_pred, average="weighted"),
    }
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    return metrics, report


def log_artifacts(model: Pipeline, split: DatasetSplit, cfg: TrainConfig, report: dict) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        (tmp_path / "classification_report.json").write_text(json.dumps(report, indent=2))

        fig, ax = plt.subplots(figsize=(14, 14))
        ConfusionMatrixDisplay.from_estimator(
            model,
            split.test[[cfg.data.text_column]],
            split.test[cfg.data.label_column],
            xticks_rotation="vertical",
            ax=ax,
            colorbar=False,
        )
        fig.tight_layout()
        fig.savefig(tmp_path / "confusion_matrix.png", dpi=100)
        plt.close(fig)

        mlflow.log_artifacts(tmp, artifact_path="evaluation")


def run(cfg: TrainConfig, data_path: Path | None = None) -> int:
    split = load_and_split(cfg.data, data_path)
    log.info("Datos: %d train / %d test (%s)", len(split.train), len(split.test), split.source_path)

    mlflow.set_experiment(cfg.experiment_name)
    with mlflow.start_run() as active_run:
        mlflow.set_tags(
            {
                "dataset.path": str(split.source_path),
                "dataset.sha256": split.sha256,
                "model.family": "tfidf-logreg",
            }
        )
        mlflow.log_params(
            {
                "data.test_size": cfg.data.test_size,
                "data.exclude_flags": ",".join(cfg.data.exclude_flags) or "none",
                "data.n_train": len(split.train),
                "data.n_classes": split.train[cfg.data.label_column].nunique(),
                **{f"tfidf.{k}": v for k, v in cfg.model.tfidf.items()},
                **{f"logreg.{k}": v for k, v in cfg.model.logreg.items()},
            }
        )
        mlflow.log_input(
            mlflow.data.from_pandas(
                split.train,
                source=str(split.source_path),
                name="bitext-train",
                targets=cfg.data.label_column,
            ),
            context="training",
        )

        model = build_pipeline(cfg)
        X_train = split.train[[cfg.data.text_column]]
        model.fit(X_train, split.train[cfg.data.label_column])

        metrics, report = evaluate(model, split, cfg)
        mlflow.log_metrics(metrics)
        log_artifacts(model, split, cfg, report)
        log.info("Métricas: %s", {k: round(v, 4) for k, v in metrics.items()})

        input_example = X_train.head(3)
        signature = infer_signature(input_example, model.predict(input_example))
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=input_example,
        )

        f1 = metrics["test_f1_macro"]
        if f1 < cfg.quality_gate.min_f1_macro:
            mlflow.set_tag("quality_gate", "failed")
            log.error(
                "Quality gate FALLÓ: f1_macro=%.4f < %.4f. El modelo no se registra.",
                f1,
                cfg.quality_gate.min_f1_macro,
            )
            return 1
        mlflow.set_tag("quality_gate", "passed")

        mv = mlflow.register_model(model_info.model_uri, cfg.registered_model_name)
        result = promote(
            MlflowClient(),
            cfg.registered_model_name,
            mv.version,
            f1,
            cfg.quality_gate.min_improvement,
        )
        mlflow.set_tag("registry.alias", result.alias)
        log.info(
            "Registrado %s v%s como '%s' (f1=%.4f, champion previo=%s) | run %s",
            cfg.registered_model_name,
            result.version,
            result.alias,
            f1,
            "ninguno" if result.champion_score is None else f"{result.champion_score:.4f}",
            active_run.info.run_id,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data", type=Path, default=None, help="Ruta al CSV (opcional)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 120)
    return run(load_config(args.config), args.data)


if __name__ == "__main__":
    sys.exit(main())
