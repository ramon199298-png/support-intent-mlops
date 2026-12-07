"""Carga de configuración desde YAML a dataclasses tipadas."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    raw_glob: str = "data/raw/**/*.csv"
    text_column: str = "instruction"
    label_column: str = "intent"
    test_size: float = 0.2
    random_state: int = 42
    exclude_flags: list[str] = field(default_factory=list)
    min_rows: int = 1000
    min_rows_per_class: int = 50


@dataclass
class ModelConfig:
    tfidf: dict = field(
        default_factory=lambda: {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True}
    )
    logreg: dict = field(default_factory=lambda: {"C": 10.0, "max_iter": 2000})


@dataclass
class QualityGate:
    min_f1_macro: float = 0.90
    min_improvement: float = 0.0


@dataclass
class TrainConfig:
    experiment_name: str = "support-intent"
    registered_model_name: str = "support-intent"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quality_gate: QualityGate = field(default_factory=QualityGate)


def load_config(path: str | Path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return TrainConfig(
        experiment_name=raw.get("experiment_name", "support-intent"),
        registered_model_name=raw.get("registered_model_name", "support-intent"),
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        quality_gate=QualityGate(**raw.get("quality_gate", {})),
    )
