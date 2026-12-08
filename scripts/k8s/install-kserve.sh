#!/usr/bin/env bash
# Instala KServe en modo Knative (cert-manager + Istio + Knative + KServe) en el
# cluster de kubectl actual, usando el instalador oficial de la release fijada.
set -euo pipefail

KSERVE_VERSION="${KSERVE_VERSION:-v0.21.0}"
CACHE_DIR="infra/k8s/.cache"
SCRIPT="${CACHE_DIR}/kserve-knative-install-${KSERVE_VERSION}.sh"
URL="https://github.com/kserve/kserve/releases/download/${KSERVE_VERSION}/kserve-knative-mode-full-install-with-manifests.sh"

echo ">> Contexto de kubectl: $(kubectl config current-context)"
if [[ "$(kubectl config current-context)" != kind-* ]]; then
  echo "!! El contexto actual no es un cluster kind. Aborto para no instalar en otro cluster." >&2
  exit 1
fi

mkdir -p "${CACHE_DIR}"
if [[ ! -s "${SCRIPT}" ]]; then
  echo ">> Descargando instalador de KServe ${KSERVE_VERSION}"
  curl -fsSL "${URL}" -o "${SCRIPT}"
fi

echo ">> Instalando cert-manager, Istio, Knative y KServe (tarda varios minutos)"
bash "${SCRIPT}"

# El instalador deja en Knative una lista de registries para los que no resuelve
# tags a digests, y esa lista no incluye kind.local. Sin esto, Knative intenta
# consultar un registry que no existe para nuestras imágenes locales y la revisión falla.
echo ">> Permitiendo imágenes locales (kind.local) en Knative"
kubectl patch knativeserving knative-serving -n knative-serving --type merge -p \
  '{"spec":{"config":{"deployment":{"registries-skipping-tag-resolving":"kind.local,ko.local,dev.local,nvcr.io,index.docker.io"}}}}'

for _ in $(seq 1 30); do
  value="$(kubectl get configmap config-deployment -n knative-serving \
    -o jsonpath='{.data.registries-skipping-tag-resolving}' 2>/dev/null || true)"
  [[ "${value}" == *kind.local* ]] && break
  sleep 2
done
echo "   registries-skipping-tag-resolving = ${value:-<sin valor>}"

kubectl create namespace "${NAMESPACE:-mlops}" --dry-run=client -o yaml | kubectl apply -f -
echo ">> KServe listo"
kubectl get pods -n kserve
