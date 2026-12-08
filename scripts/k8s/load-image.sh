#!/usr/bin/env bash
# Carga una imagen local en los nodos del cluster kind.
set -euo pipefail

IMAGE="$1"
CLUSTER="${CLUSTER:-mlops}"

if kind load docker-image "${IMAGE}" --name "${CLUSTER}"; then
  exit 0
fi

# Con el "containerd image store" de Docker Desktop, `kind load` a veces falla
# (content digest not found). Plan B: importar el tar directo en containerd.
echo ">> kind load falló; importando con ctr" >&2
for node in $(kind get nodes --name "${CLUSTER}"); do
  docker save "${IMAGE}" | docker exec -i "${node}" ctr --namespace=k8s.io images import --all-platforms -
done
