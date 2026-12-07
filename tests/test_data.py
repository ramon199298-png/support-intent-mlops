import pandas as pd
import pytest

from support_intent.config import DataConfig
from support_intent.data import (
    DataValidationError,
    apply_flag_filter,
    load_and_split,
    validate,
)


def test_split_is_stratified(synthetic_csv):
    cfg = DataConfig(min_rows=100, min_rows_per_class=10)
    split = load_and_split(cfg, synthetic_csv)

    assert len(split.train) + len(split.test) == 1200
    assert set(split.train["intent"]) == set(split.test["intent"])
    assert len(split.sha256) == 64


def test_missing_column_fails(synthetic_csv):
    df = pd.read_csv(synthetic_csv).drop(columns=["intent"])
    with pytest.raises(DataValidationError, match="Faltan columnas"):
        validate(df, DataConfig(min_rows=10))


def test_small_class_fails(synthetic_csv):
    df = pd.read_csv(synthetic_csv)
    df = pd.concat([df, df.head(1).assign(intent="rare_intent")])
    with pytest.raises(DataValidationError, match="menos de"):
        validate(df, DataConfig(min_rows=10, min_rows_per_class=5))


def test_null_text_fails(synthetic_csv):
    df = pd.read_csv(synthetic_csv)
    df.loc[0, "instruction"] = None
    with pytest.raises(DataValidationError, match="nulos"):
        validate(df, DataConfig(min_rows=10))


def test_flag_filter():
    df = pd.DataFrame({"flags": ["B", "BL", "BQZ", None]})
    assert len(apply_flag_filter(df, ["L"])) == 3
    assert len(apply_flag_filter(df, ["Q", "L"])) == 2
    assert len(apply_flag_filter(df, [])) == 4
