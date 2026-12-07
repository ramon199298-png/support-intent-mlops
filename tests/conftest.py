"""Fixtures: un dataset sintético con el mismo esquema que Bitext, para que
los tests corran en CI sin descargar el dataset real."""

from __future__ import annotations

import random

import mlflow
import pandas as pd
import pytest

INTENTS = {
    "cancel_order": [
        "cancel my order {n}",
        "i want to cancel order {n}",
        "please cancel purchase {n}",
    ],
    "track_order": ["where is my order {n}", "track order {n}", "status of my package {n}"],
    "get_refund": ["i want a refund for {n}", "refund my money {n}", "how do i get my refund {n}"],
    "change_password": ["reset my password {n}", "change my password {n}", "forgot password {n}"],
}
CATEGORY = {
    "cancel_order": "ORDER",
    "track_order": "ORDER",
    "get_refund": "REFUND",
    "change_password": "ACCOUNT",
}


@pytest.fixture
def synthetic_csv(tmp_path):
    rng = random.Random(0)
    rows = []
    for intent, templates in INTENTS.items():
        for i in range(300):
            rows.append(
                {
                    "flags": rng.choice(["B", "BL", "BQZ", "BLZ"]),
                    "instruction": rng.choice(templates).format(n=i),
                    "category": CATEGORY[intent],
                    "intent": intent,
                    "response": f"Sure, I can help with {intent}.",
                }
            )
    path = tmp_path / "raw" / "bitext.csv"
    path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def mlflow_local(tmp_path, monkeypatch):
    """Tracking + registry en SQLite temporal (sin servidor)."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    monkeypatch.chdir(tmp_path)
    yield uri
    mlflow.set_tracking_uri(None)
