PYTHON ?= python3.11
VENV := .venv
COMPOSE := docker compose -f docker/docker-compose.yml
MLFLOW_TRACKING_URI ?= http://localhost:5000

.PHONY: setup mlflow-up mlflow-down lint pipeline split sample dummy-model train thresholds thresholds-write test-data test-model test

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

split:
	python -m pipelines.split

sample:
	python -m scripts.make_sample

dummy-model:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m scripts.make_dummy_model

train:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m pipelines.train

thresholds:
	python -m pipelines.thresholds $(if $(MODEL_TYPE),--model-type $(MODEL_TYPE),)

thresholds-write:
	python -m pipelines.thresholds --write

test-data:
	pytest tests/data

test-model:
	pytest tests/model

test: lint test-data test-model
