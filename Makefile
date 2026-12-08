SHELL := /bin/bash
# Python >= 3.11 para crear el venv. En Mac: `brew install python@3.12`.
PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python
COMPOSE := docker compose -f infra/local/docker-compose.yml --env-file .env
DATASET := bitext/Bitext-customer-support-llm-chatbot-training-dataset

# Variables de .env (puerto, tracking URI, etc.) disponibles para make y los scripts.
-include .env
export
MLFLOW_PORT ?= 5001
MLFLOW_TRACKING_URI ?= http://localhost:$(MLFLOW_PORT)
export PYTHONPATH := src

.DEFAULT_GOAL := help

help: ## Muestra esta ayuda
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.env:
	cp .env.example .env

$(VENV)/bin/activate: requirements.txt requirements-dev.txt
	@command -v $(PYTHON) >/dev/null || { echo "No encuentro '$(PYTHON)'. Instálalo con: brew install python@3.12"; exit 1; }
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || { echo "Se necesita Python >= 3.11 (tienes $$($(PYTHON) --version))"; exit 1; }
	rm -rf $(VENV)
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements-dev.txt
	touch $(VENV)/bin/activate

setup: $(VENV)/bin/activate .env ## Crea el venv e instala dependencias

data: setup ## Descarga el dataset de Hugging Face a data/raw
	$(VENV)/bin/hf download $(DATASET) --repo-type dataset --local-dir data/raw

up: .env ## Levanta Postgres + MLflow (http://localhost:5001)
	$(COMPOSE) up -d --build --wait

down: ## Apaga el stack (conserva los datos)
	$(COMPOSE) down

nuke: ## Apaga el stack y BORRA volúmenes (runs y modelos)
	$(COMPOSE) down -v

logs: ## Logs del servidor MLflow
	$(COMPOSE) logs -f mlflow

lint: setup ## Ruff
	$(VENV)/bin/ruff check src tests

test: setup ## Tests unitarios (no necesitan el stack)
	$(VENV)/bin/pytest -q

train: setup ## Entrena, registra y promueve el modelo en MLflow
	$(PY) -m support_intent.train --config configs/train.yaml

predict: setup ## Smoke test contra el modelo champion
	$(PY) -m support_intent.predict "I want to cancel my order" "where is my refund?" "I forgot my password"


# ---------------------------------------------------------------------------
# Fase 2a: Kubernetes local (kind) + KServe
# ---------------------------------------------------------------------------
CLUSTER := mlops
export NAMESPACE := mlops
export KSERVE_VERSION := v0.21.0
export IMAGE_REPO := kind.local/support-intent-predictor
MODEL_REF ?= champion
PERCENT ?= 20
N ?= 50
MSG ?= I want to cancel my order

k8s-check: ## Verifica que kind, kubectl y docker estén instalados
	@for bin in docker kind kubectl; do command -v $$bin >/dev/null || { echo "Falta $$bin (brew install $$bin)"; exit 1; }; done
	@docker info >/dev/null 2>&1 || { echo "Docker no responde: abre Docker Desktop"; exit 1; }
	@echo "OK: docker, kind y kubectl disponibles"

cluster-up: k8s-check ## Crea el cluster kind 'mlops'
	@kind get clusters | grep -qx $(CLUSTER) || kind create cluster --config infra/k8s/kind-config.yaml
	kubectl cluster-info --context kind-$(CLUSTER)

cluster-down: ## Borra el cluster kind
	kind delete cluster --name $(CLUSTER)

kserve-install: ## Instala cert-manager, Istio, Knative y KServe en el cluster
	kubectl config use-context kind-$(CLUSTER)
	scripts/k8s/install-kserve.sh

serve-build: setup ## Empaqueta un modelo del registry en una imagen y la carga en kind (MODEL_REF=champion|<versión>)
	@mkdir -p serving/build
	$(PY) scripts/export_model.py --ref $(MODEL_REF) --out serving/build/model > serving/build/VERSION
	@v=$$(cat serving/build/VERSION); \
	  echo ">> Construyendo $(IMAGE_REPO):v$$v"; \
	  docker build --provenance=false --sbom=false -f serving/predictor/Dockerfile \
	    --build-arg MODEL_VERSION=$$v -t $(IMAGE_REPO):v$$v serving && \
	  CLUSTER=$(CLUSTER) scripts/k8s/load-image.sh $(IMAGE_REPO):v$$v

serve-deploy: serve-build ## Despliega MODEL_REF con el 100% del tráfico
	scripts/k8s/deploy.sh $$(cat serving/build/VERSION)

serve-canary: serve-build ## Canary: MODEL_REF recibe PERCENT% del tráfico (default 20)
	scripts/k8s/deploy.sh $$(cat serving/build/VERSION) $(PERCENT)

serve-promote: ## Promueve el canary al 100%
	kubectl patch isvc support-intent -n $(NAMESPACE) --type json \
	  -p '[{"op":"remove","path":"/spec/predictor/canaryTrafficPercent"}]'
	kubectl wait --for=condition=Ready isvc/support-intent -n $(NAMESPACE) --timeout=300s

serve-rollback: ## Rollback: manda 0% al canary (todo vuelve a la versión estable)
	kubectl patch isvc support-intent -n $(NAMESPACE) --type merge \
	  -p '{"spec":{"predictor":{"canaryTrafficPercent":0}}}'
	kubectl wait --for=condition=Ready isvc/support-intent -n $(NAMESPACE) --timeout=300s

serve-status: ## Estado del InferenceService, revisiones y pods
	kubectl get isvc -n $(NAMESPACE)
	@echo
	kubectl get revisions -n $(NAMESPACE)
	@echo
	kubectl get pods -n $(NAMESPACE)

serve-predict: ## Manda una predicción al InferenceService (MSG="...")
	scripts/k8s/predict.sh "$(MSG)"

serve-traffic: ## Manda N peticiones y cuenta cuántas respondió cada versión
	TRAFFIC=$(N) scripts/k8s/predict.sh "$(MSG)"

.PHONY: help setup data up down nuke logs lint test train predict \
	k8s-check cluster-up cluster-down kserve-install serve-build serve-deploy \
	serve-canary serve-promote serve-rollback serve-status serve-predict serve-traffic
