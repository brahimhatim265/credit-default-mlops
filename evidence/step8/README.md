# Preuves de l'étape 8 (à produire avec de vraies sorties)

Aucune sortie n'est inventée : chaque fichier est la sortie réelle de la commande indiquée, lancée dans
`~/credit-default-mlops` avec `.venv` activé, sur la machine qui héberge le service (voir
`docs/integration_runbook.md`, qui donne l'ordre à suivre).

| Fichier | Commande | Qui |
|---|---|---|
| `show_registry_before.txt` | `python -m scripts.show_registry --output evidence/step8/show_registry_before.txt` (avant la release) | A |
| `check_model_contract.txt` | `python -m scripts.check_model_contract --alias staging --sql serving/init_db.sql --output evidence/step8/check_model_contract.txt` | A |
| `health_before.json` | `curl -s http://localhost:8000/health \| tee evidence/step8/health_before.json` | A ou B |
| `verify_before.txt`, `verify_before.json` | `python -m scripts.verify_integration --expect-alias production --output evidence/step8/verify_before` | A |
| `smoke_test_output.txt` | `python -m scripts.smoke_test --url http://localhost:8001 --alias staging 2>&1 \| tee evidence/step8/smoke_test_output.txt` | B |
| `release_output.txt`, `release_log.md` | `python -m scripts.release … 2>&1 \| tee evidence/step8/release_output.txt` puis `cp reports/release_log.md evidence/step8/` | B |
| `show_registry_after.txt` | `python -m scripts.show_registry --output evidence/step8/show_registry_after.txt` (après la release) | A |
| `health_after.json` | `curl -s http://localhost:8000/health \| tee evidence/step8/health_after.json` | A ou B |
| `verify_after.txt`, `verify_after.json` | `python -m scripts.verify_integration --expect-alias production --output evidence/step8/verify_after` (contient une réponse `/predict` complète) | A |
| `check_model_contract_production.txt` | `python -m scripts.check_model_contract --alias production --sql serving/init_db.sql --output evidence/step8/check_model_contract_production.txt` | A |
| `predictions_row.txt` | commande de B montrant une ligne de `predictions` (A ne lit pas `serving.db`) | B |
| `make_test_output.txt` | `make lint test-data test-model 2>&1 \| tee evidence/step8/make_test_output.txt` | A |
| `git_diff_configs.txt` | `git diff main -- configs/ params.yaml 2>&1 \| tee evidence/step8/git_diff_configs.txt` (vide attendu) | A |
| Captures d'écran (à ajouter) | registre MLflow (alias `production`, tag `previous_production_version`) ; `/health` avant et après ; un `/predict` (`http://localhost:8000/docs`) ; ligne de `predictions` (B) | étudiant |
