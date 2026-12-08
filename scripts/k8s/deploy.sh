#!/usr/bin/env bash
# Aplica el InferenceService con una versión del modelo.
#   deploy.sh <model_version> [canary_percent]
# Sin canary_percent, la nueva versión recibe el 100% del tráfico.
set -euo pipefail

VERSION="$1"
CANARY="${2:-}"
NAMESPACE="${NAMESPACE:-mlops}"
IMAGE_REPO="${IMAGE_REPO:-kind.local/support-intent-predictor}"
TEMPLATE="infra/k8s/manifests/inferenceservice.yaml"

render() {
  sed -e "s#__NAMESPACE__#${NAMESPACE}#g" \
      -e "s#__IMAGE__#${IMAGE_REPO}:v${VERSION}#g" \
      -e "s#__MODEL_VERSION__#${VERSION}#g" \
      "${TEMPLATE}" |
  if [[ -n "${CANARY}" ]]; then
    sed -e "s#__CANARY__#${CANARY}#"
  else
    grep -v "canaryTrafficPercent"
  fi
}

if [[ -n "${CANARY}" ]] && ! kubectl get isvc support-intent -n "${NAMESPACE}" >/dev/null 2>&1; then
  echo "!! No hay un InferenceService previo: el primer despliegue debe ser sin canary (make serve-deploy)." >&2
  exit 1
fi

echo ">> Desplegando support-intent v${VERSION} ${CANARY:+(canary ${CANARY}%)}"
render | kubectl apply -f -
kubectl wait --for=condition=Ready "isvc/support-intent" -n "${NAMESPACE}" --timeout=300s
kubectl get isvc support-intent -n "${NAMESPACE}"
