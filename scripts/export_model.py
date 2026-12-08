"""Exporta una versión del MLflow Model Registry a una carpeta local.

Acepta un alias (champion, challenger) o un número de versión e imprime en
stdout el número de versión resuelto, para usarlo como tag de la imagen.

Uso:
    python scripts/export_model.py --ref champion --out serving/build/model
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="support-intent")
    parser.add_argument("--ref", default="champion", help="Alias o número de versión")
    parser.add_argument("--out", default="serving/build/model")
    args = parser.parse_args()

    client = MlflowClient()
    if args.ref.isdigit():
        mv = client.get_model_version(args.model, args.ref)
    else:
        mv = client.get_model_version_by_alias(args.model, args.ref)

    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(args.out)
    mlflow.artifacts.download_artifacts(f"models:/{args.model}/{mv.version}", dst_path=args.out)

    print(f"Exportado {args.model} v{mv.version} ({args.ref}) a {args.out}", file=sys.stderr)
    print(mv.version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
