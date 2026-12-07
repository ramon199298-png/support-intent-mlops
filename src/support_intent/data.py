"""Carga, validación y split del dataset Bitext customer support."""

from __future__ import annotations

import glob
import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from support_intent.config import DataConfig

REQUIRED_COLUMNS = ["flags", "instruction", "category", "intent", "response"]


class DataValidationError(ValueError):
    """El dataset no cumple el contrato esperado."""


@dataclass
class DatasetSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    source_path: Path
    sha256: str


def find_raw_file(raw_glob: str) -> Path:
    matches = sorted(glob.glob(raw_glob, recursive=True))
    if not matches:
        raise FileNotFoundError(
            f"No se encontró ningún CSV con el patrón '{raw_glob}'. "
            "Descarga el dataset con `make data`."
        )
    return Path(matches[0])


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(df: pd.DataFrame, cfg: DataConfig) -> None:
    """Contrato mínimo de datos: si falla, el pipeline se detiene antes de entrenar."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Faltan columnas: {missing}")

    if len(df) < cfg.min_rows:
        raise DataValidationError(f"Solo hay {len(df)} filas (mínimo {cfg.min_rows}).")

    for col in (cfg.text_column, cfg.label_column):
        nulls = int(df[col].isna().sum())
        if nulls:
            raise DataValidationError(f"La columna '{col}' tiene {nulls} valores nulos.")

    empty_text = int((df[cfg.text_column].astype(str).str.strip() == "").sum())
    if empty_text:
        raise DataValidationError(f"Hay {empty_text} textos vacíos en '{cfg.text_column}'.")

    counts = df[cfg.label_column].value_counts()
    small = counts[counts < cfg.min_rows_per_class]
    if not small.empty:
        raise DataValidationError(
            f"Clases con menos de {cfg.min_rows_per_class} ejemplos: {small.to_dict()}"
        )


def apply_flag_filter(df: pd.DataFrame, exclude_flags: list[str]) -> pd.DataFrame:
    if not exclude_flags:
        return df
    flags = df["flags"].fillna("").astype(str)
    mask = flags.apply(lambda f: not any(letter in f for letter in exclude_flags))
    return df[mask].reset_index(drop=True)


def load_and_split(cfg: DataConfig, path: Path | None = None) -> DatasetSplit:
    path = path or find_raw_file(cfg.raw_glob)
    df = pd.read_csv(path)
    df = apply_flag_filter(df, cfg.exclude_flags)
    validate(df, cfg)

    train, test = train_test_split(
        df,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=df[cfg.label_column],
    )
    return DatasetSplit(
        train=train.reset_index(drop=True),
        test=test.reset_index(drop=True),
        source_path=path,
        sha256=file_sha256(path),
    )
