PYTHON ?= python3.11
VENV := .venv
COMPOSE := docker compose -f docker/docker-compose.yml
MLFLOW_TRACKING_URI ?= http://localhost:5000

.PHONY: setup mlflow-up mlflow-down lint pipeline pipeline-force compare-models split sample dummy-model train thresholds thresholds-write test-data test-model test-api test gate audit model-card promote demo-nominal demo-fail-data demo-fail-gate init-db export-feedback monitoring-up monitoring-logs

# Start MLflow and the API
up:
	$(COMPOSE) up -d --build mlflow api

# Stop all services
down:
	$(COMPOSE) down

# Follow API logs
api-logs:
	$(COMPOSE) logs -f api

# Open a shell inside the API container
api-shell:
	$(COMPOSE) exec api /bin/sh

.PHONY: up down api-logs api-shell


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

# Steps 6 and 7: the whole pipeline (prepare, split, reference, train, gate, audit, model_card). Needs MLflow (make mlflow-up).
# DVC runs only the stages whose inputs changed; the verdict of the gate is printed at the end and
# the command FAILS (exit 1) if the candidate is rejected (the pipeline itself went to the end).
pipeline:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) dvc repro
	python -m scripts.pipeline_verdict

# Step 6: choice of the final model on the TRAIN set only (no MLflow, the test set is not read).
compare-models:
	python -m pipelines.compare_models

# Re-runs EVERY stage (new candidate: the gate refuses to evaluate the same run twice).
pipeline-force:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) dvc repro --force
	python -m scripts.pipeline_verdict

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

test-api:
	pytest tests/api

test: lint test-data test-model

# Step 5: quality gate and promotion up to `staging` (RUN_ID = id of a candidate run, see make train).
gate:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	@test -n "$(RUN_ID)" || { echo "usage: make gate RUN_ID=<run id>"; exit 2; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m pipelines.gate --run-id $(RUN_ID)

# Step 7: fairness audit of the model that passed the gate (reports/fairness_table.csv and .md), then
# its model card (reports/model_card.md). Both also run inside `make pipeline` (DVC stages `audit`
# and `model_card`). RUN_ID optional for `audit`: without it the last candidate is audited.
audit:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m pipelines.fairness_audit $(if $(RUN_ID),--run-id $(RUN_ID),)

model-card:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	python -m pipelines.model_card

# RUN_ID optional: without it, the last candidate (reports/last_train_run.json) is promoted.
# The model card (reports/model_card.md) is mandatory: promote.py refuses a run without a matching card.
promote:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m scripts.promote $(if $(RUN_ID),--run-id $(RUN_ID),)

# The three demos: each succeeds (exit 0) when the EXPECTED behaviour is observed.
demo-nominal:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m scripts.demo nominal

demo-fail-data:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m scripts.demo fail-data

demo-fail-gate:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m scripts.demo fail-gate

init-db:
	python -c "from serving.config import load_settings; from serving.database import init_db; init_db(load_settings().database_path)"

FEEDBACK_CONTAINER ?= api-feedback-simulation
FEEDBACK_OUTPUT ?= data/feedback/feedback_export.csv

export-feedback:
	$(COMPOSE) exec -T api python -m serving.export_feedback $(if $(OUTPUT),--output "$(OUTPUT)",)

	@mkdir -p "$(dir $(FEEDBACK_OUTPUT))"
	docker exec "$(FEEDBACK_CONTAINER)" python -m scripts.export_feedback > "$(FEEDBACK_OUTPUT).tmp"
	mv "$(FEEDBACK_OUTPUT).tmp" "$(FEEDBACK_OUTPUT)"
	@echo "Export disponible : $(FEEDBACK_OUTPUT)"

monitoring-up:
	$(COMPOSE) build api
	$(COMPOSE) up -d mlflow api prometheus grafana alertmanager decision-webhook

monitoring-logs:
	$(COMPOSE) logs -f prometheus grafana alertmanager decision-webhook