"""Promoción de modelos en el MLflow Model Registry usando aliases.

- `champion`: la versión que se sirve en producción.
- `challenger`: la última versión que pasó el quality gate pero no superó al champion.
"""

from __future__ import annotations

from dataclasses import dataclass

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

CHAMPION = "champion"
CHALLENGER = "challenger"
METRIC = "test_f1_macro"


@dataclass
class PromotionResult:
    version: str
    alias: str
    new_score: float
    champion_score: float | None


def get_champion_score(client: MlflowClient, model_name: str) -> float | None:
    try:
        mv = client.get_model_version_by_alias(model_name, CHAMPION)
    except MlflowException:
        return None
    return client.get_run(mv.run_id).data.metrics.get(METRIC)


def promote(
    client: MlflowClient,
    model_name: str,
    version: str,
    new_score: float,
    min_improvement: float = 0.0,
) -> PromotionResult:
    champion_score = get_champion_score(client, model_name)

    if champion_score is None or new_score >= champion_score + min_improvement:
        alias = CHAMPION
    else:
        alias = CHALLENGER

    client.set_registered_model_alias(model_name, alias, version)
    client.set_model_version_tag(model_name, version, "promotion", alias)
    return PromotionResult(version, alias, new_score, champion_score)
