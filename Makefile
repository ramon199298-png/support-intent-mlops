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
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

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

.PHONY: help setup data up down nuke logs lint test train predict
