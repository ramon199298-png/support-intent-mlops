#!/usr/bin/env bash
# Manda peticiones al InferenceService a través del ingress gateway de Istio.
#   predict.sh "mensaje 1" "mensaje 2"    -> una predicción
#   TRAFFIC=50 predict.sh "mensaje"       -> 50 peticiones y conteo por versión
set -euo pipefail

NAMESPACE="${NAMESPACE:-mlops}"
NAME="support-intent"
LOCAL_PORT="${LOCAL_PORT:-8081}"
TRAFFIC="${TRAFFIC:-0}"

HOST="$(kubectl get isvc "${NAME}" -n "${NAMESPACE}" -o jsonpath='{.status.url}' | sed -E 's#^https?://##')"
if [[ -z "${HOST}" ]]; then
  echo "!! El InferenceService no tiene URL todavía. Revisa: make serve-status" >&2
  exit 1
fi

kubectl port-forward -n istio-system svc/istio-ingressgateway "${LOCAL_PORT}:80" >/dev/null 2>&1 &
PF_PID=$!
trap 'kill ${PF_PID} 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do
  curl -s -o /dev/null "http://localhost:${LOCAL_PORT}" && break
  sleep 0.5
done

instances="$(python3 -c 'import json,sys; print(json.dumps({"instances": sys.argv[1:]}))' "$@")"
call() {
  curl -s -H "Host: ${HOST}" -H "Content-Type: application/json" \
    "http://localhost:${LOCAL_PORT}/v1/models/${NAME}:predict" -d "${instances}"
}

if [[ "${TRAFFIC}" -gt 0 ]]; then
  echo ">> ${TRAFFIC} peticiones a ${HOST}; respuestas por versión del modelo:"
  for _ in $(seq 1 "${TRAFFIC}"); do call; echo; done |
    grep -o '"model_version":"[^"]*"' | sort | uniq -c
else
  echo ">> POST http://${HOST}/v1/models/${NAME}:predict"
  call
  echo
fi
