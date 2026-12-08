import importlib.util
from pathlib import Path

import mlflow
import pytest

pytest.importorskip("kserve")
from kserve.errors import InvalidInput  # noqa: E402

from support_intent.config import DataConfig, QualityGate, TrainConfig  # noqa: E402
from support_intent.train import run  # noqa: E402

SERVER = Path(__file__).parents[1] / "serving" / "predictor" / "server.py"
spec = importlib.util.spec_from_file_location("predictor_server", SERVER)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_to_frame_accepts_dicts_and_strings():
    df = server.to_frame([{"instruction": "a"}, "b"])
    assert df["instruction"].tolist() == ["a", "b"]


@pytest.mark.parametrize("bad", [None, [], [5], [{"text": "x"}]])
def test_to_frame_rejects_bad_input(bad):
    with pytest.raises(InvalidInput):
        server.to_frame(bad)


def test_predictor_end_to_end(synthetic_csv, mlflow_local, tmp_path):
    cfg = TrainConfig(
        experiment_name="test",
        registered_model_name="support-intent-test",
        data=DataConfig(min_rows=100, min_rows_per_class=10),
        quality_gate=QualityGate(min_f1_macro=0.5),
    )
    assert run(cfg, synthetic_csv) == 0
    model_dir = mlflow.artifacts.download_artifacts(
        "models:/support-intent-test@champion", dst_path=str(tmp_path / "model")
    )

    predictor = server.IntentClassifier("support-intent", model_dir, model_version="1")
    out = predictor.predict(
        {"instances": ["please cancel purchase 3", {"instruction": "track order 9"}]}
    )

    assert out["predictions"] == ["cancel_order", "track_order"]
    assert out["model_version"] == "1"
