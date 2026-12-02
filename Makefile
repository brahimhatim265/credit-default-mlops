PYTHON ?= python3.11
VENV := .venv
COMPOSE := docker compose -f docker/docker-compose.yml

.PHONY: setup mlflow-up mlflow-down lint pipeline test-data test-model test

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

mlflow-up:
	$(COMPOSE) up -d mlflow
	@echo "Waiting for MLflow on http://localhost:5000 ..."
	@for i in $$(seq 1 30); do curl -sf http://localhost:5000/health >/dev/null && echo "MLflow is up" && exit 0; sleep 2; done; echo "MLflow did not start in time"; exit 1

mlflow-down:
	$(COMPOSE) down

lint:
	ruff check .

pipeline:
	dvc repro

test-data:
	pytest tests/data

test-model:
	pytest tests/model

test: lint test-data test-model
