"""Smoke test: carga el modelo `champion` desde el registry y predice.

Uso:
    python -m support_intent.predict "I want to cancel my order"
"""

from __future__ import annotations

import argparse
import sys

import mlflow
import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="+", help="Mensajes de cliente a clasificar")
    parser.add_argument("--model-uri", default="models:/support-intent@champion")
    args = parser.parse_args(argv)

    model = mlflow.pyfunc.load_model(args.model_uri)
    preds = model.predict(pd.DataFrame({"instruction": args.texts}))
    for text, intent in zip(args.texts, preds, strict=True):
        print(f"{intent:<28} <- {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
