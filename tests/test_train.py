import mlflow
import pandas as pd
from mlflow import MlflowClient

from support_intent.config import DataConfig, QualityGate, TrainConfig
from support_intent.registry import CHALLENGER, CHAMPION
from support_intent.train import run


def _cfg(min_f1=0.5, min_improvement=0.0):
    return TrainConfig(
        experiment_name="test",
        registered_model_name="support-intent-test",
        data=DataConfig(min_rows=100, min_rows_per_class=10),
        quality_gate=QualityGate(min_f1_macro=min_f1, min_improvement=min_improvement),
    )


def test_first_model_becomes_champion(synthetic_csv, mlflow_local):
    assert run(_cfg(), synthetic_csv) == 0

    client = MlflowClient()
    mv = client.get_model_version_by_alias("support-intent-test", CHAMPION)
    assert str(mv.version) == "1"

    model = mlflow.pyfunc.load_model("models:/support-intent-test@champion")
    preds = model.predict(pd.DataFrame({"instruction": ["please cancel purchase 7"]}))
    assert preds[0] == "cancel_order"


def test_not_better_model_becomes_challenger(synthetic_csv, mlflow_local):
    run(_cfg(), synthetic_csv)
    # Exigimos una mejora imposible: la v2 no puede reemplazar al champion.
    assert run(_cfg(min_improvement=1.0), synthetic_csv) == 0

    client = MlflowClient()
    assert str(client.get_model_version_by_alias("support-intent-test", CHAMPION).version) == "1"
    assert str(client.get_model_version_by_alias("support-intent-test", CHALLENGER).version) == "2"


def test_quality_gate_blocks_registration(synthetic_csv, mlflow_local):
    assert run(_cfg(min_f1=1.01), synthetic_csv) == 1
    assert MlflowClient().search_registered_models() == []
