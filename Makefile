PYTHON ?= python3.11
VENV := .venv
COMPOSE := docker compose -f docker/docker-compose.yml
MLFLOW_TRACKING_URI ?= http://localhost:5000

.PHONY: init-env setup mlflow-up mlflow-down lint pipeline pipeline-force compare-models split sample dummy-model train thresholds thresholds-write test-data test-model test-api test gate audit model-card promote demo-nominal demo-fail-data demo-fail-gate init-db export-feedback monitoring-up monitoring-logs feedback-csv retrain-set retrain-cv retrain

# Initialise les répertoires et les secrets locaux.
init-env:
	$(PYTHON) -m scripts.init_environment

# Start MLflow and the API
up: init-env
	$(COMPOSE) up -d --build mlflow api

.PHONY: start status

# Initialise et démarre l'ensemble du projet MLOps.
start:
	$(MAKE) init-env
	$(MAKE) setup-if-needed
	$(VENV)/bin/python -u -m scripts.start_project

# Affiche l'état des services.
status:
	$(COMPOSE) ps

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

.PHONY: setup-if-needed

# Installe les dépendances uniquement si nécessaire.
setup-if-needed:
	@set -eu; \
	expected=$$(sha256sum requirements.txt | cut -d ' ' -f 1); \
	marker="$(VENV)/.requirements.sha256"; \
	if [ -x "$(VENV)/bin/python" ] \
		&& [ -f "$$marker" ] \
		&& [ "$$(cat "$$marker")" = "$$expected" ] \
		&& "$(VENV)/bin/python" -m pip check >/dev/null 2>&1; then \
		echo "[OK] Environnement Python déjà initialisé"; \
	else \
		echo "[INFO] Installation des dépendances"; \
		$(MAKE) setup; \
		"$(VENV)/bin/python" -m pip check; \
		printf '%s\n' "$$expected" > "$$marker"; \
	fi

mlflow-up: init-env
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
# Step 9: `make promote SCENARIO=<name>` promotes the candidate of reports/retrain/<name>/ (its own run
# file and its own card). The run id is printed first. Only `staging` is set: `production` is B's.
PROMOTE_RUN_INFO := $(if $(SCENARIO),reports/retrain/$(SCENARIO)/last_train_run.json,reports/last_train_run.json)
promote:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	@echo "Run to promote (staging only): $(if $(RUN_ID),$(RUN_ID),$$(python -c "import json; print(json.load(open('$(PROMOTE_RUN_INFO)'))['run_id'])"))"
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m scripts.promote $(if $(RUN_ID),--run-id $(RUN_ID),) $(if $(SCENARIO),--run-info $(PROMOTE_RUN_INFO) --model-card reports/retrain/$(SCENARIO)/model_card.md,)

# Step 9 (life loop). The feedback is SIMULATED (replay of a batch by the API). One scenario = one folder
# data/feedback/<SCENARIO>/ holding feedback.csv (export of B for THAT scenario base) and ONE replay journal.
SCENARIO ?=
REPLAY_LOG ?= $(shell find data/feedback/$(SCENARIO) -name 'replay_log_*.csv' 2>/dev/null | sort)
EXPECT ?= $(if $(filter degraded,$(SCENARIO)),rejected,passed)

# A does not read the database: it validates the CSV exported by B (contract_model.md section 9).
# B: make export-feedback FEEDBACK_CONTAINER=<container of the scenario> FEEDBACK_OUTPUT=data/feedback/<SCENARIO>/feedback.csv
feedback-csv:
	@test -n "$(SCENARIO)" || { echo "usage: make feedback-csv SCENARIO=<promotion|degraded|rollback>"; exit 2; }
	@test -f data/feedback/$(SCENARIO)/feedback.csv || { echo "data/feedback/$(SCENARIO)/feedback.csv missing: ask B for 'make export-feedback FEEDBACK_CONTAINER=<scenario container> FEEDBACK_OUTPUT=data/feedback/$(SCENARIO)/feedback.csv'"; exit 2; }
	python -m pipelines.validate_feedback_export data/feedback/$(SCENARIO)/feedback.csv $(if $(filter 1,$(words $(REPLAY_LOG))),--replay-log $(REPLAY_LOG),)

# BATCH_LABELS: batch label(s) written in the journal for the retraining lot (default: feedback_train feedback_retrain;
# simulate_drift.py writes feedback_monitor whatever its input: make retrain-set SCENARIO=degraded BATCH_LABELS=feedback_monitor).
retrain-set:
	@test -n "$(SCENARIO)" || { echo "usage: make retrain-set SCENARIO=<promotion|degraded>"; exit 2; }
	@test "$(words $(REPLAY_LOG))" = "1" || { echo "exactly one replay journal replay_log_*.csv expected under data/feedback/$(SCENARIO)/ (found: '$(REPLAY_LOG)')"; exit 2; }
	python -m pipelines.build_retrain_set --feedback-csv data/feedback/$(SCENARIO)/feedback.csv --replay-log $(REPLAY_LOG) --scenario $(SCENARIO) --output-dir data/feedback/$(SCENARIO) $(if $(BATCH_LABELS),--batch-labels $(BATCH_LABELS),)

# Estimate the effect of the retraining set by cross-validation (no MLflow, the fixed test set is not read).
retrain-cv:
	@test -n "$(SCENARIO)" || { echo "usage: make retrain-cv SCENARIO=<name>"; exit 2; }
	python -m pipelines.retrain cv --scenario $(SCENARIO)

# Retrain, then the gate ONCE; audit and model card only if it passes. Never promotes. All outputs in reports/retrain/<SCENARIO>/.
# EXPECT=passed|rejected|any: exit 0 only if the verdict is the expected one (the verdict itself is a result).
retrain:
	@curl -sf $(MLFLOW_TRACKING_URI)/health >/dev/null || { echo "MLflow server not reachable at $(MLFLOW_TRACKING_URI): run 'make mlflow-up' first"; exit 1; }
	@test -n "$(SCENARIO)" || { echo "usage: make retrain SCENARIO=<promotion|degraded>"; exit 2; }
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) python -m pipelines.retrain run --scenario $(SCENARIO) --expect $(EXPECT) --tracking-uri $(MLFLOW_TRACKING_URI)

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

# Export CSV en lecture seule depuis le conteneur sélectionné.
# FEEDBACK_CONTAINER=api désigne le service de production.
FEEDBACK_CONTAINER ?= api-feedback-simulation
FEEDBACK_OUTPUT ?= $(if $(OUTPUT),$(OUTPUT),data/feedback/feedback_export.csv)

export-feedback:
	@set -eu; \
	out="$(FEEDBACK_OUTPUT)"; \
	mkdir -p "$$(dirname "$$out")"; \
	tmp=$$(mktemp "$$out.XXXXXX"); \
	trap 'rm -f "$$tmp"' EXIT; \
	if [ "$(FEEDBACK_CONTAINER)" = "api" ]; then \
		$(COMPOSE) exec -T api python -m scripts.export_feedback > "$$tmp"; \
	else \
		docker exec "$(FEEDBACK_CONTAINER)" python -m scripts.export_feedback > "$$tmp"; \
	fi; \
	mv "$$tmp" "$$out"; \
	echo "Export disponible : $$out"

monitoring-up: init-env
	$(COMPOSE) build api
	$(COMPOSE) up -d mlflow api prometheus grafana alertmanager decision-webhook

monitoring-logs:
	$(COMPOSE) logs -f prometheus grafana alertmanager decision-webhook