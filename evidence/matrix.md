# Matrice des preuves

| Exigence | Fichier | Commande | Résultat attendu | Capture |
|---|---|---|---|---|
| Fichier brut conforme à sa SHA256 (#3, #39) | `evidence/step1/sha256sum_check.txt`, `evidence/step1/SHA256SUMS.txt` | `cd data/raw && sha256sum -c SHA256SUMS` | `OK` | `evidence/step1/sha256sum_check.txt` |
| Pipeline DVC reproductible (#12) | `evidence/step1/dvc_repro_1.txt`, `dvc.lock` (copie : `evidence/step1/dvc.lock.txt`) | `make pipeline` | l'étape `prepare` s'exécute | `evidence/step1/dvc_repro_1.txt` |
| Seconde exécution sans recalcul (#12) | `evidence/step1/dvc_repro_2.txt` | `make pipeline` (2e fois) | `Stage 'prepare' didn't change, skipping` | `evidence/step1/dvc_repro_2.txt` |
| Tests de données (schémas, prétraitement, audit, SHA256) (#9, #10, #38) | `evidence/step1/make_test_data.txt` | `make test-data` | tous les tests réussis | `evidence/step1/make_test_data.txt` |
| Fichiers invalides rejetés avec un message clair (#10) | `evidence/step1/reject_invalid_credit.txt`, `tests/fixtures/invalid_credit*.csv` | `python -m pipelines.prepare --raw tests/fixtures/invalid_credit.csv …` | code de sortie 1, colonnes fautives citées, rien écrit | `evidence/step1/reject_invalid_credit.txt` |
| Arrêt sur SHA256 incorrecte (#39) | `evidence/step1/reject_wrong_sha256.txt` | `python -m pipelines.prepare --raw <copie altérée> --sums <SHA256SUMS>` | `SHA256 mismatch`, code de sortie 1 | `evidence/step1/reject_wrong_sha256.txt` |
| Exploration des données (#10) | `reports/data_exploration.md` (copie : `evidence/step1/data_exploration.md`) | `python -m pipelines.explore` | 30 000 lignes, 22,12 % de défauts, doublons et valeurs non documentées | `evidence/step1/data_exploration.md` |
| Dictionnaire de données et provenance (#3, #39) | `docs/data_dictionary.md` | lecture | provenance, colonnes, pièges | — |
| Échantillon de test stratifié, déterministe (#37) | `evidence/step2/make_sample.txt`, `evidence/step2/sample_sha256_run1.txt`, `evidence/step2/sample_sha256_run2.txt` | `make sample` (2 fois) | 500 lignes, ≈ 22 % de défauts, SHA256 identiques | `evidence/step2/sample_sha256_run2.txt` |
| Modèle factice enregistré (alias `production`, tag `dummy=true`) (#18, #19) | `evidence/step2/make_dummy_model.txt` | `make dummy-model` | version 1 de `credit_default_model`, alias `production` | `evidence/step2/registry_models.png` |
| Chargement par alias, signature `double`/`long`, sortie (n, 2) (#41) | `evidence/step2/load_by_alias.txt` | `mlflow.sklearn.load_model("models:/credit_default_model@production")` | probabilité dans [0, 1], 21 colonnes, sortie `(-1, 2)` | `evidence/step2/load_by_alias.txt` |
| Tests du modèle avec MLflow | `evidence/step2/make_test_model_with_mlflow.txt` | `make test-model` | 23 réussis, dont chargement en processus neuf | `evidence/step2/make_test_model_with_mlflow.txt` |
| Tests sans MLflow ni sorties DVC (compatibilité CI) (#37) | `evidence/step2/make_test_model_without_mlflow.txt` | `make lint test-data test-model` serveur arrêté, `data/processed/` absent | 27 + 17 réussis, 6 ignorés (registre) | `evidence/step2/make_test_model_without_mlflow.txt` |
| Découpage en 4 lots disjoints, stratifié, déterministe (#11, #43) | `evidence/step3/dvc_repro_1.txt`, `reports/split_report.md` (copie : `evidence/step3/split_report.md`) | `make pipeline` | `train` 70 %, `test` 15 %, `feedback_retrain` 7,5 %, `feedback_monitor` 7,5 %, défauts ≈ 22,1 % partout | `evidence/step3/dvc_repro_1.txt` |
| Seconde exécution sans recalcul (#12) | `evidence/step3/dvc_repro_2.txt` | `make pipeline` (2e fois) | `Stage 'split' didn't change, skipping` | `evidence/step3/dvc_repro_2.txt` |
| Tests anti-fuite (#11, #43) | `evidence/step3/make_test_data.txt`, `evidence/step3/make_test_model.txt` | `make test-data test-model` | aucune ligne commune entre lots, union = données, prétraitement ajusté sur le train seul | `evidence/step3/make_test_data.txt` |
| Modèle de référence mesuré par validation croisée, deux exécutions identiques (#13) | `evidence/step3/make_train_1.txt`, `evidence/step3/make_train_2.txt` | `make train` (2 fois) | mêmes métriques `cv_*` ; ROC-AUC out-of-fold < 0,85 | `evidence/step3/make_train_2.txt` |
| Calibration vérifiée, règle écrite avant le résultat (#14) | `evidence/step3/calibration_curve.png`, `evidence/step3/calibration_report.md` | `make train` | courbe de fiabilité, Brier, décision de recalibration justifiée | `evidence/step3/calibration_curve.png` |
| Modèle du run chargeable dans un processus neuf (#41) | `evidence/step3/make_test_model_with_mlflow.txt` | `make test-model` (MLflow démarré) | test d'intégration réussi, registre inchangé | `evidence/step3/mlflow_run.png`, `evidence/step3/mlflow_run_artifact.png` |
| Tests sans MLflow ni sorties DVC (compatibilité CI) (#37) | `evidence/step3/make_test_without_mlflow.txt` | `make lint test-data test-model` serveur arrêté, `data/processed/` absent | verts ; tests ignorés avec raison affichée | `evidence/step3/make_test_without_mlflow.txt` |
| Seuils dérivés des coûts (Ca = 100, Cr = 30, Cm = 18), zone d'examen existante (#15) | `evidence/step4/make_thresholds.txt`, `evidence/step4/costs.yaml.txt`, `evidence/step4/thresholds.yaml.txt` | `make thresholds` puis `python -m pipelines.thresholds --write` | `accept_below` = 0,18 ; `reject_from` = 0,40 ; condition Cm < 23,08 respectée | `evidence/step4/make_thresholds.txt` |
| Part d'examen ≤ 25 %, sensibilité ±0,01, calibration aux seuils avec effectifs (#15, #14) | `evidence/step4/threshold_report.md` (+ 3 figures `threshold_*.png`) | `make thresholds` | examen 16,2 % ; pire cas de la grille ±0,02 : 20,7 % ; effectifs par intervalle | `evidence/step4/threshold_score_distribution.png` |
| Valeurs de la gate sans `null`, règle écrite, bruit estimé (#16, #17) | `evidence/step4/gate.yaml.txt`, `evidence/step4/threshold_report.md` §6 | `make thresholds` | rappel ≥ 0,56 ; précision ≥ 0,39 ; PR-AUC ≥ 0,36 ; tolérance 0,015 ; la référence passe, un score aléatoire échoue | `evidence/step4/gate.yaml.txt` |
| `decisions.md` : #15 et #17 « Décidé », section 7 remplie, limite connue | `evidence/step4/decisions_section7.md` | lecture | tableau complet avec valeurs, justifications et date | à relire par B |
| `test.csv` jamais lu (#11) | `evidence/step4/make_thresholds.txt` | `grep` + `make thresholds` avec `test.csv` déplacé | aucune lecture dans `thresholds.py` ; le script tourne sans le fichier | `evidence/step4/make_thresholds.txt` |
| Entraînement de référence avec les seuils définitifs (#13, contrat §5) | `evidence/step4/make_train.txt` | `make train` | `cv_pr_auc` 0,5018, `cv_roc_auc` 0,7255, `cv_brier` 0,1402 identiques à l'étape 3 ; rappel 0,597, précision 0,425, F1 0,496 ; run de référence : `23fec34b504d4b53a246445640d1eff5` | `evidence/step4/run_MLflow_step4.png` |
| Tests de l'étape 4 (lint, données, modèle) avec et sans `data/processed/` ni MLflow (#37) | `evidence/step4/make_lint.txt`, `evidence/step4/make_test_data.txt`, `evidence/step4/make_test_model_without_mlflow.txt`, `evidence/step4/make_tests_without_data_nor_mlflow.txt` | `make lint test-data test-model` | verts ; tests sur données réelles ignorés avec raison affichée | `evidence/step4/make_tests_without_data_nor_mlflow.txt` |
| Gate qualité : 5 conditions, rapport JSON + Markdown, test fixe lu une seule fois (#11, #17) | `evidence/step5/gate_report_accepted.json` et `.md`, `evidence/step5/gate_report_rejected.json` et `.md` | `make demo-nominal`, `make demo-fail-gate` | candidat accepté : conditions 2 à 5 réussies, condition 1 sautée (production factice) ; candidat rejeté : conditions en échec nommées avec valeur et seuil | à produire (sorties des démos) |
| Cas nominal : version enregistrée, tag `gate_status=passed`, alias `staging`, `production` inchangé (#18, #40) | `evidence/step5/demo_nominal.txt`, `evidence/step5/acceptance_log.md` | `make demo-nominal 2>&1 \| tee evidence/step5/demo_nominal.txt` | toutes les vérifications `[OK]`, ligne « acceptée » | fait : screenshot_version_staging.png |
| Échec de données : arrêt avant entraînement, rapport, rien d'écrasé (#29) | `evidence/step5/demo_fail_data.txt`, `evidence/step5/data_quality_report_invalid.md` | `make demo-fail-data 2>&1 \| tee evidence/step5/demo_fail_data.txt` | code non nul de la préparation, aucun run créé, `data/processed/` et registre inchangés | à produire |
| Échec de gate : non-promotion explicite, nombre de versions inchangé (#17, #29) | `evidence/step5/demo_fail_gate.txt`, `evidence/step5/acceptance_log.md` | `make demo-fail-gate 2>&1 \| tee evidence/step5/demo_fail_gate.txt` | run `gate_status=rejected` + artefact `gate_report.json`, ligne « rejetée » | fait : screenshot_run_rejected1.png, screenshot_run_rejected2.png |
| Tests de la gate et de `promote.py` sans MLflow ni `data/processed/` (#37) | `evidence/step5/make_test_model.txt`, `evidence/step5/make_lint.txt` | `make lint test-data test-model` | verts ; tests marqués ignorés avec raison affichée | à produire |
| Choix du modèle final sur le train seulement, critère écrit avant les résultats (#5, #13) | `reports/model_comparison.md`, `evidence/step6/threshold_report_hist_gradient_boosting.md` | `make compare-models` | 3 conditions remplies, HistGradientBoosting retenu ; le test n'est pas lu (`pipelines/compare_models.py` n'appelle que `train.csv`) | — |
| Deux exécutions complètes donnent les mêmes métriques (#12) | `evidence/step6/dvc_repro_force.txt`, `evidence/step6/metrics_two_runs.txt` | `make pipeline-force` | `train_metrics.json` et `gate_metrics.json` identiques, 6 décimales | — |
| Seconde exécution sans changement ne recalcule rien (#12) | `evidence/step6/dvc_repro_2.txt` | `make pipeline` (2e fois) | 5 étapes « didn't change, skipping » | — |
| Gate dans DVC avec `--report-only` (#46) | `evidence/step6/dvc_repro_force.txt`, `reports/gate_metrics.json` | `make pipeline-force` | verdict PASSED, code de sortie 0 | — |
| `promote.py` réutilise le verdict, `staging` déplacé, `production` intact (#47, #18) | `evidence/step6/promote_output.txt`, `evidence/step6/registry_state.txt` | `make promote` | version 3 enregistrée, `staging` 2 → 3, `production` non touché | fait : screenshot_version3_artifacts.png (page du modèle journalisé m-f380acd2, source de la version 3) |
| Un run déjà enregistré n'est pas enregistré deux fois (#47) | `evidence/step6/promote_twice.txt` | `make promote` (2e fois) | refus, code 2, aucune nouvelle version | — |
| Run rejeté ou verdict incohérent refusé (#47) | `evidence/step6/promote_refuses_rejected.txt` | `python -m scripts.promote --run-id <run rejeté>` | refus, rien enregistré | — |
| Le fichier de référence suit la version enregistrée (#48) | `evidence/step6/registry_download.txt`, `evidence/step6/reference_distribution_extract.txt` | téléchargement `models:/credit_default_model@staging/reference_distribution.json` dans un processus neuf | fichier identique à `data/processed/reference_distribution.json` | fait : screenshot_version3_artifacts.png (page du modèle journalisé m-f380acd2, source de la version 3) |
| Un run MLflow par modèle, mêmes métriques `cv_*` (#5) | `evidence/step6/train_logistic_regression_run.txt`, `evidence/step6/dvc_repro_force.txt` | `python -m pipelines.train --model-type logistic_regression ...` | deux runs dans l'expérience `credit-default` | fait : screenshot_compare_two_runs.png |
| Tests et lint verts (#37) | `evidence/step6/make_test_output.txt` | `make lint test-data test-model` | tous réussis | — |
| Reproduction en clone propre (#12) | `evidence/step6/clean_clone_pipeline.txt`, `evidence/step6/clean_clone_comparison.txt` | `git clone` dans `/tmp`, `make setup`, `make pipeline` | verdict PASSED ; `train_metrics.json` et `gate_metrics.json` identiques à l'original ; seul l'identifiant du run change dans `dvc.lock` | — |
| Tests verts sans `data/processed/` ni MLflow (#37) | `evidence/step6/tests_without_data_or_mlflow.txt` | clone neuf puis `MLFLOW_TRACKING_URI=http://localhost:59999 make lint test-data test-model` | verts ; tests d'intégration ignorés avec la raison affichée | — |
| Audit d'équité généré par une commande, avec limites (#28, #52, #53) | `evidence/step7/fairness_report.md`, `evidence/step7/fairness_table.csv`, `evidence/step7/make_audit_output.txt` | `make audit` | audit généré, 6 groupes + ensemble, limites incluses | — |
| Model card générée sans chiffre saisi à la main (#28) | `evidence/step7/model_card.md`, `evidence/step7/make_model_card_output.txt` | `make model-card` | fichier généré (144 lignes) | — |
| La version promue contient `model_card.md` et `reference_distribution.json` (#50, #48) | `evidence/step7/registry_download_card.txt` | `make promote` / `make demo-nominal`, puis téléchargement par alias dans un processus neuf | v4 enregistrée, 2 fichiers téléchargés par alias | `evidence/step7/mlflow_v4_model_card.png` |
| `promote.py` refuse un run sans carte, `production` intact (#50) | `evidence/step7/promote_refuses_without_card.txt` | `python -m scripts.promote --model-card /tmp/absent.md` | refus code 2, rien enregistré, `production` intact | — |
| L'audit n'a rien modifié (#53) | `evidence/step7/git_diff_configs.txt` | `git diff main -- configs/ params.yaml` | sortie vide | — |
| Tests et lint verts (#37) | `evidence/step7/make_test_output.txt` | `make lint test-data test-model` | 358 tests model + 43 tests data réussis, lint propre | — |


## Hamza — Étape 2 : Validation des schémas de l'API

| Exigence | Fichier | Commande | Résultat attendu |
|---|---|---|---|
| Validation des 21 variables | `serving/schemas.py` | `make test-api` | Requête nominale acceptée |
| Rejet des données invalides | `tests/api/test_schemas.py` | `make test-api` | ValidationError |
| Rejet des variables exclues | `tests/api/test_schemas.py` | `make test-api` | SEX, MARRIAGE et ID refusés |
| Respect des données brutes | `serving/schemas.py` | `make test-api` | EDUCATION brute et factures négatives acceptées |
| Validation du feedback | `tests/api/test_schemas.py` | `make test-api` | UUID et labels contrôlés |
| Validation des seuils | `tests/api/test_schemas.py` | `make test-api` | Seuils incohérents refusés |
| Qualité du code | `evidence/person_b/step2/lint.txt` | `ruff check serving/ tests/api/` | Aucun problème détecté |

## Hamza — Étape 3 : Service de prédiction FastAPI

| Exigence | Fichier | Commande | Résultat attendu |
|---|---|---|---|
| Configuration du service | `serving/config.py` | `pytest tests/api/test_config.py` | Configuration valide |
| Seuils métier configurables | `serving/decision.py` | `pytest tests/api/test_decision.py` | Décisions conformes |
| Interface du modèle | `serving/model_loader.py` | `pytest tests/api/test_model_loader.py` | 21 features, types conformes |
| Traçabilité du modèle | `serving/model_loader.py` | Test de chargement par version | Version exacte chargée |
| Disponibilité du modèle | `serving/main.py` | `GET /health` | HTTP 200 |
| Modèle indisponible | `serving/main.py` | `GET /health` sans modèle | HTTP 503 |
| Prédiction nominale | `serving/main.py` | `POST /predict` | Probabilité et décision |
| Requête invalide | `serving/main.py` | `POST /predict` avec AGE=150 | HTTP 422 |
| Qualité du code | `evidence/person_b/step3/lint.txt` | `ruff check serving/ tests/api/` | Aucun problème |

## Hamza — Étape 4 : Journalisation SQLite et feedback

| Exigence | Fichier | Commande | Preuve |
|---|---|---|---|
| Création de la base SQLite | `serving/init_db.sql` | `make init-db` | `evidence/hamza/step4/database_schema.txt` |
| Conformité du schéma SQL | `tests/api/test_database.py` | `make test-api` | `evidence/hamza/step4/test_database.txt` |
| Activation WAL et clés étrangères | `serving/database.py` | `make test-api` | `evidence/hamza/step4/database_schema.txt` |
| Journalisation des prédictions | `serving/main.py` | `POST /predict` | `evidence/hamza/step4/predict_stored.png` |
| Conservation des features brutes | `tests/api/test_database.py` | `make test-api` | `evidence/hamza/step4/test_database.txt` |
| Enregistrement du feedback | `serving/main.py` | `POST /feedback` | `evidence/hamza/step4/feedback_success.png` |
| Rejet des doublons | `serving/database.py` | `POST /feedback` | `evidence/hamza/step4/feedback_duplicate.png` |
| Rejet des identifiants inconnus | `serving/database.py` | `POST /feedback` | `evidence/hamza/step4/feedback_not_found.png` |
| Validation du label réel | `serving/schemas.py` | `POST /feedback` | `evidence/hamza/step4/feedback_invalid.png` |
| Export des données de feedback | `serving/export_feedback.py` | `make export-feedback` | `evidence/hamza/step4/feedback_sample.csv` |
| Tests automatisés | `tests/api/` | `make test-api` | `evidence/hamza/step4/make_test_api.txt` |
| Qualité du code | `serving/` | `ruff check serving/ tests/api/` | `evidence/hamza/step4/lint.txt` |

## Hamza — Étape 5 : Rechargement atomique et tests de contrat API

| Exigence | Fichier | Commande | Preuve |
|---|---|---|---|
| Disponibilité du modèle | `tests/api/test_health.py` | `pytest tests/api/test_health.py` | `evidence/hamza/step5/test_health.txt` |
| Contrat de prédiction | `tests/api/test_predict.py` | `pytest tests/api/test_predict.py` | `evidence/hamza/step5/test_predict.txt` |
| Contrat de feedback | `tests/api/test_feedback.py` | `pytest tests/api/test_feedback.py` | `evidence/hamza/step5/test_feedback.txt` |
| Authentification administrateur | `serving/main.py` | `POST /admin/reload` | `evidence/hamza/step5/reload_unauthorized.txt` |
| Rechargement nominal | `serving/main.py` | `POST /admin/reload` | `evidence/hamza/step5/reload_success.txt` |
| Rechargement atomique | `tests/api/test_reload.py` | `pytest tests/api/test_reload.py` | `evidence/hamza/step5/test_reload.txt` |
| Conservation du modèle en cas d'échec | `tests/api/test_reload.py` | `pytest tests/api/test_reload.py` | `evidence/hamza/step5/test_reload.txt` |
| Isolation de l'instance staging | `tests/api/test_predict.py` | `pytest tests/api/test_predict.py` | `evidence/hamza/step5/test_predict.txt` |
| Échec contrôlé de persistance | `tests/api/test_predict.py` | `pytest tests/api/test_predict.py` | `evidence/hamza/step5/test_predict.txt` |
| Tests automatisés de l'API | `tests/api/` | `make test-api` | `evidence/hamza/step5/make_test_api.txt` |
| Qualité du code | `serving/` | `ruff check serving/ tests/api/` | `evidence/hamza/step5/lint.txt` |


## Hamza — Étape 6 : Dockerisation et intégration

| Exigence | Fichier | Commande | Preuve |
|---|---|---|---|
| Image Docker de l'API | `docker/api/Dockerfile` | `docker compose build api` | `evidence/hamza/step6/docker_build.txt` |
| Versions identiques à l'entraînement | `requirements.txt` | Vérification dans le conteneur | `evidence/hamza/step6/container_versions.txt` |
| Module commun disponible | `common/preprocessing.py` | Import Python dans Docker | `evidence/hamza/step6/container_versions.txt` |
| Service API dans Compose | `docker/docker-compose.yml` | `docker compose config` | `evidence/hamza/step6/compose_config.txt` |
| Connexion HTTP à MLflow | `docker/docker-compose.yml` | `GET /health` | `evidence/hamza/step6/health_docker.png` |
| Persistance SQLite | `docker/docker-compose.yml` | Vérification du volume | `evidence/hamza/step6/compose_ps.txt` |
| Un seul worker Uvicorn | `docker/api/Dockerfile` | Vérification de la commande | `evidence/hamza/step6/docker_build.txt` |
| Prédiction dans Docker | `serving/main.py` | `POST /predict` | `evidence/hamza/step6/predict_docker.png` |
| Feedback dans Docker | `serving/main.py` | `POST /feedback` | `evidence/hamza/step6/feedback_docker.png` |
| Test WAL Docker / WSL | `scripts/test_wal_concurrency.py` | Test de 200 prédictions et feedbacks | `evidence/hamza/step6/wal_test.txt` |
| Export CSV depuis le conteneur | `serving/export_feedback.py` | `make export-feedback` | `evidence/hamza/step6/export_feedback.txt` |

## Hamza - Étape 7 : Mise en production contrôlée

| Exigence | Implémentation | Preuve |
|---|---|---|
| Smoke test réel du candidat | scripts/smoke_test.py | evidence/step8/ |
| Mise en production contrôlée | scripts/release.py | evidence/hamza/step7/release_tests.txt |
| Refus d'un candidat non validé | tests/api/test_release.py | evidence/hamza/step7/release_tests.txt |
| Refus en l'absence d'un candidat staging | scripts/release.py | evidence/hamza/step7/release_missing_staging.txt |
| Production avant le refus | GET /health | evidence/hamza/step7/health_before_release.json |
| Production inchangée après refus | GET /health | evidence/hamza/step7/health_after_refusal.json |
| Récupération après échec de rechargement | tests/api/test_release.py | evidence/hamza/step7/release_tests.txt |
| Traçabilité des opérations | reports/release_log.md | Journal des mises en production |
| Absence de régression API | tests/api/ | evidence/hamza/step7/api_tests.txt |
| Qualité du code | Ruff | evidence/hamza/step7/lint.txt |
| Mise en production du modèle réel (v1 vers v4) | scripts/release.py | evidence/step8/ |
| Vérification du modèle avant et après release | GET /health | evidence/step8/ |
| Traçabilité de la version précédente | Registre MLflow | evidence/step8/ |
| Cohérence des probabilités sur 28 observations | API et modèle local | evidence/step8/ |
| Confirmation indépendante de la mise en production | scripts/release.py | evidence/hamza/step10/redeployment.txt |

### Étape 8 — Intégration continue (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| CI automatisée | .github/workflows/ci.yml | evidence/hamza/step8/ci_success.png |
| Qualité du code | make lint | evidence/hamza/step8/lint.txt |
| Tests de données et du modèle | make test-data test-model | evidence/hamza/step8/data_model_tests.txt |
| Tests API | make test-api | evidence/hamza/step8/api_tests.txt |
| Packaging reproductible | docker compose build api | evidence/hamza/step8/docker_build.txt |
| Validation Compose | docker compose config --quiet | evidence/hamza/step8/compose_validation.txt |
| Détection d'un échec contrôlé | Job Lint | evidence/hamza/step8/ci_failure.png |
| Correction et nouvelle validation | GitHub Actions | evidence/hamza/step8/ci_runs.md |
| Protection de la branche main | GitHub Branch Protection | evidence/hamza/step8/branch_protection.png |
| Traçabilité des exécutions | GitHub Actions | evidence/hamza/step8/ci_runs.md |

**Limites :**

La CI ne lance pas l'entraînement complet du modèle et
n'effectue aucun déploiement automatique en production.


## Étape 8 : intégration du vrai modèle dans le service

Statut : intégration réalisée le 2026-12-09 (version 1 → version 4) ; sorties réelles dans `evidence/step8/`. Toutes les preuves et captures sont archivées.

| Exigence | Fichier | Commande | Résultat attendu | Capture |
|---|---|---|---|---|
| Outils d'intégration testés sans MLflow, sans API, sans `data/processed/` (#58) | `evidence/step8/make_test_output.txt`, `tests/model/test_integration_tools.py` | `make lint test-data test-model` | verts ; 25 tests des outils réussis | `evidence/step8/` (voir colonne Fichier) |
| Registre avant la release (#18, #40) | `evidence/step8/show_registry_before.txt` | `python -m scripts.show_registry` | `production` sur le factice (`dummy=true`), `staging` sur le candidat, `gate_status=passed` | `evidence/step8/registre-mlflow.png` |
| Conformité du modèle au contrat (#41) | `evidence/step8/check_model_contract.txt` | `python -m scripts.check_model_contract --alias staging --sql serving/init_db.sql` | `RESULT: PASSED` ; environnement enregistré = `requirements.txt` | `evidence/step8/check_model_contract.txt` |
| `/health` avant la release (#24) | `evidence/step8/health_before.json`, `evidence/step8/verify_before.txt` | `curl -s http://localhost:8000/health` ; `python -m scripts.verify_integration` | `model_version` = version du factice | `evidence/step8/health-avant-apres.png` |
| Test de fumée de Hamza sur `staging` (#24, #40) | `evidence/step8/smoke_test_output.txt` | `python -m scripts.smoke_test --url http://localhost:8001 --alias staging` | `SMOKE TEST: PASSED` | `evidence/step8/` (voir colonne Fichier) |
| Release et journal (#40) | `evidence/step8/release_output.txt`, `evidence/step8/release_log.md` | `python -m scripts.release …` | `RELEASE: SUCCESS`, ligne `SUCCESS` dans le journal | `evidence/step8/` (voir colonne Fichier) |
| Registre après la release : alias `production`, tag `previous_production_version` (#19, #40) | `evidence/step8/show_registry_after.txt` | `python -m scripts.show_registry` | `production` sur la version promue, tag = version du factice, autres versions inchangées | `evidence/step8/registre-mlflow.png` |
| `/health` après la release (#19, #20) | `evidence/step8/health_after.json` | `curl -s http://localhost:8000/health` | `model_version` = version promue, `model_loaded = true` | `evidence/step8/health-avant-apres.png` |
| `/predict` : mêmes scores que le modèle local, décisions conformes aux seuils, 422 conformes (#18, #41) | `evidence/step8/verify_after.txt`, `evidence/step8/verify_after.json` | `python -m scripts.verify_integration --expect-alias production` | `RESULT: PASSED` ; écart maximal ≤ 1e-6 | `evidence/step8/predict-docs.png` |
| Ligne de `predictions` avec 21 features et `model_version` (#42) | `evidence/step8/predictions_row.txt` (fourni par B) | commande de B (à compléter par B) | 21 features + `model_version` de la version promue | `evidence/step8/predictions-row.png` |
| Contrat du modèle v1.3 et décisions #54 à #58 | `docs/contract_model.md`, `decisions/decisions.md` | lecture, PR relue par B | écarts documentés (section 13) | — |

### Étape 9 — Rejeu, export et simulation (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| Rejeu des observations | scripts/replay_feedback.py | evidence/hamza/step9/stable_replay.txt |
| Journal distinct par rejeu | replay_log_<lot>.csv | Journal généré par le script |
| Validation des données | tests/api/test_feedback_replay.py | evidence/hamza/step9/feedback_tests.txt |
| Reproductibilité | Seed configurable | evidence/hamza/step9/feedback_tests.txt |
| Export SQLite en lecture seule | scripts/export_feedback.py | evidence/hamza/step9/stable_export.txt |
| Respect du WAL | make export-feedback | evidence/hamza/step9/stable_export.txt |
| Scénario stable | scripts/simulate_drift.py | evidence/hamza/step9/stable_replay.txt |
| Scénario dégradé | scripts/simulate_drift.py | evidence/hamza/step9/concept_replay.txt |
| Inversion effective des labels | Comparaison des exports | evidence/hamza/step9/scenario_comparison.txt |
| Export du scénario dégradé | make export-feedback | evidence/hamza/step9/concept_export.txt |
| Absence de régression | make test-api | evidence/hamza/step9/api_tests.txt |
| Qualité du code | make lint | evidence/hamza/step9/lint.txt |

### Étape 10 — Rollback manuel (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| Mécanisme de rollback | scripts/rollback.py | evidence/hamza/step10/rollback_tests.txt |
| Refus sans version précédente | scripts/rollback.py | evidence/hamza/step10/rollback_refused.txt |
| Refus sans impact sur la production | GET /health | evidence/hamza/step10/health_after_refusal.json |
| Récupération après échec | tests/api/test_rollback.py | evidence/hamza/step10/rollback_tests.txt |
| Protection contre les demandes obsolètes | expected-current | evidence/hamza/step10/rollback_tests.txt |
| Simulation sans modification | dry-run | evidence/hamza/step10/rollback_tests.txt |
| Traçabilité | reports/release_log.md | Journal des opérations |
| Procédure d'exploitation | docs/runbook.md | Section Retour arrière |
| Absence de régression | make test-api | evidence/hamza/step10/api_tests.txt |
| Qualité du code | make lint | evidence/hamza/step10/lint.txt |
| État initial de la production | GET /health | evidence/hamza/step10/health_before_real_rollback.json |
| Rollback opérationnel (v4 vers v1) | scripts/rollback.py | evidence/hamza/step10/rollback_success.txt |
| Vérification de la version restaurée | GET /health | evidence/hamza/step10/health_after_real_rollback.json |
| Cohérence du registre après rollback | MLflow | evidence/hamza/step10/registry_after_rollback.txt |
| Conservation de l'alias staging | MLflow | evidence/hamza/step10/registry_after_rollback.txt |
| Fonctionnement des prédictions après rollback | scripts/smoke_test.py | evidence/hamza/step10/smoke_after_rollback.txt |
| Redéploiement contrôlé (v1 vers v4) | scripts/release.py | evidence/hamza/step10/redeployment.txt |

**Statut :** Étape validée.

Les tests automatisés et le scénario de refus ont été
réalisés par Hamza.

La validation opérationnelle du rollback et du redéploiement
a été réalisée par Brahim sur son environnement local.

### Étape 11 — Instrumentation Prometheus (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| Instrumentation HTTP | serving/metrics.py | evidence/hamza/step11/api_metrics.txt |
| Exposition des métriques | GET /metrics | evidence/hamza/step11/api_metrics.txt |
| Collecte Prometheus | monitoring/prometheus/prometheus.yml | evidence/hamza/step11/prometheus_targets.json |
| Disponibilité du service | PromQL up | evidence/hamza/step11/prometheus_up.json |
| Version du modèle | model_info | evidence/hamza/step11/model_version.png |
| Métriques de performance | serving/model_metrics.py | evidence/hamza/step11/metrics_tests.txt |
| Scénario stable | simulate_drift.py | evidence/hamza/step11/stable_metrics.txt |
| Scénario concept drift | simulate_drift.py | evidence/hamza/step11/concept_metrics.txt |
| Tests automatisés | tests/api/test_metrics.py | evidence/hamza/step11/metrics_tests.txt |
| Absence de régression | make test-api | evidence/hamza/step11/api_tests.txt |
| Qualité du code | make lint | evidence/hamza/step11/lint.txt |

### Étape 12 — Détection de dérive avec PSI (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| Calcul du PSI | serving/drift.py | evidence/hamza/step12/drift_tests.txt |
| Gestion des proportions nulles | Epsilon et renormalisation | evidence/hamza/step12/drift_tests.txt |
| Respect des bornes de référence | np.searchsorted, side=left | evidence/hamza/step12/drift_tests.txt |
| Compatibilité référence | reference_distribution_sample.json | evidence/hamza/step12/drift_tests.txt |
| Fenêtre glissante par version | read_recent_predictions | evidence/hamza/step12/drift_tests.txt |
| Gestion des données insuffisantes | refresh_drift_metrics | evidence/hamza/step12/drift_tests.txt |
| Scénario nominal | simulate_drift.py | evidence/hamza/step12/stable_metrics.txt |
| Scénario dégradé | simulate_drift.py | evidence/hamza/step12/data_drift_metrics.txt |
| Comparaison des distributions | PSI par feature | evidence/hamza/step12/psi_comparison.txt |
| Collecte Prometheus | model_feature_drift | evidence/hamza/step12/prometheus_psi.json |
| Décisions opérationnelles | docs/runbook.md | Section Détection de dérive |
| Absence de régression | make test-api | evidence/hamza/step12/api_tests.txt |
| Qualité du code | make lint | evidence/hamza/step12/lint.txt |

### Étape 13 — Tableaux de bord Grafana (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| Intégration de Grafana | docker/docker-compose.yml | evidence/hamza/step13/docker_ps.txt |
| Disponibilité Grafana | API /api/health | evidence/hamza/step13/grafana_health.json |
| Provisioning automatique | monitoring/grafana/provisioning/ | evidence/hamza/step13/grafana_service.png |
| Dashboard versionné | monitoring/grafana/dashboards/credit-default.json | evidence/hamza/step13/dashboard_validation.txt |
| Surveillance du service | Dashboard Grafana | evidence/hamza/step13/grafana_service.png |
| Scénario nominal PSI | Dashboard Grafana | evidence/hamza/step13/grafana_stable_psi.png |
| Scénario de dérive | Dashboard Grafana | evidence/hamza/step13/grafana_degraded_psi.png |
| Identification des features dégradées | PSI par feature | evidence/hamza/step13/grafana_top_features.png |
| Évolution temporelle de la dérive | Prometheus et Grafana | evidence/hamza/step13/grafana_psi_evolution.png |
| Performance sur feedback | Recall et Brier | evidence/hamza/step13/grafana_model_performance.png |
| Séparation production/simulation | Variable Grafana job | monitoring/grafana/dashboards/credit-default.json |
| Décisions opérationnelles | docs/runbook.md | Section Tableau de bord Grafana |
| Validation Docker Compose | docker compose config | evidence/hamza/step13/compose_validation.txt |
| Absence de régression | make test-api | evidence/hamza/step13/api_tests.txt |
| Qualité du code | make lint | evidence/hamza/step13/lint.txt |

### Étape 14 — Webhook de décision (Hamza)

| Exigence | Implémentation | Preuve |
|---|---|---|
| Webhook disponible | monitoring/webhook/main.py | evidence/hamza/step14/webhook_health.json |
| Authentification du webhook | HTTP Bearer | evidence/hamza/step14/webhook_integration.txt |
| Moteur de décision | monitoring/webhook/decision_engine.py | evidence/hamza/step14/webhook_tests.txt |
| Réception des alertes | Alertmanager webhook_configs | evidence/hamza/step14/webhook_delivery_logs.txt |
| Journalisation persistante | SQLite | evidence/hamza/step14/decision_journal.json |
| Protection contre les doublons | Contrainte UNIQUE | evidence/hamza/step14/webhook_tests.txt |
| Résolution des incidents | send_resolved | evidence/hamza/step14/decision_journal_after_resolution.json |
| Persistance après redémarrage | Volume Docker | evidence/hamza/step14/decision_journal_after_restart.json |
| Protection de la production | Séparation des environnements | evidence/hamza/step14/production_after_drift.json |
| Tests de non-régression | make test-api | evidence/hamza/step14/webhook_api_tests.txt |
| Qualité du code | Ruff | evidence/hamza/step14/webhook_lint.txt |
| Contrôleur de rollback automatique | monitoring/webhook/rollback_controller.py | evidence/hamza/step14/automatic_rollback_tests.txt |
| Vérification indépendante des métriques | API Prometheus | evidence/hamza/step14/automatic_rollback_tests.txt |
| Volume minimal et représentation des classes | model_feedback_positive_count | evidence/hamza/step14/automatic_rollback_tests.txt |
| Refus d'une cible factice réelle | MLflow Model Registry | evidence/hamza/step14/rollback_dummy_refusal.txt |
| Refus des alertes simulées | Webhook de décision | evidence/hamza/step14/rollback_webhook_protection.txt |
| Protection contre les tentatives répétées | rollback_attempts | evidence/hamza/step14/automatic_rollback_tests.txt |
| Journalisation des résultats | SQLite | evidence/hamza/step14/rollback_decisions.json |
| Non-régression du rollback manuel | scripts/rollback.py | evidence/hamza/step14/rollback_regression_tests.txt |
| Changement de population | scripts/simulate_drift.py | evidence/hamza/step14/scenarios/population_tests.txt |
| Scénario nominal avec le modèle réel | feedback_monitor.csv | evidence/hamza/step14/scenarios/stable/metrics.txt |
| Changement de population observé | Scénario population | evidence/hamza/step14/scenarios/population/metrics.txt |
| Dégradation simulée des performances | Scénario concept | evidence/hamza/step14/scenarios/concept/metrics.txt |
| Comparaison des scénarios | Recall, Brier et PSI | evidence/hamza/step14/scenarios/comparison.md |
| Alerte de performance | Prometheus | evidence/hamza/step14/scenarios/concept/prometheus_alerts.json |
| Notification reçue | Alertmanager | evidence/hamza/step14/scenarios/concept/alertmanager_alerts.json |
| Décision opérationnelle | Webhook | evidence/hamza/step14/scenarios/performance_decisions.json |
| Production préservée | API et MLflow | evidence/hamza/step14/scenarios/final_registry.txt |

### Étape 14 — Alertes, décisions et rollback automatique (Hamza)

| Exigence | Implémentation / preuve | Résultat |
|---|---|---|
| Alertes automatisées | `monitoring/prometheus/rules/alerts.yml` | Règles d'alerte implémentées |
| Validation des règles | `monitoring/prometheus/rules/alerts_test.yml` | Tests des scénarios d'alerte |
| Transmission des alertes | `monitoring/alertmanager/alertmanager.yml` | Notifications transmises au webhook |
| Moteur de décision | `monitoring/webhook/decision_engine.py` | Décisions explicites et journalisées |
| Rollback automatique sécurisé | `monitoring/webhook/rollback_controller.py` | Contrôles de sécurité et tests simulés |
| Scénario stable | `evidence/hamza/step14/scenarios/stable/` | Rappel 78,05 %, Brier 0,136381 |
| Dérive de population | `evidence/hamza/step14/scenarios/population/` | PSI maximal 0,201775 |
| Dérive de concept | `evidence/hamza/step14/scenarios/concept/` | Rappel 28,65 %, Brier 0,587331 |
| Comparaison des scénarios | `evidence/hamza/step14/scenarios/comparison.md` | Comparaison des 21 variables et des performances |
| Refus du rollback simulé | `evidence/hamza/step14/scenarios/performance_decisions.json` | ROLLBACK_REFUSED_SIMULATION |
| Protection de la production | `evidence/hamza/step14/scenarios/final_production_health.json` | API disponible, version 2 |
| Préservation du registre | `evidence/hamza/step14/scenarios/final_registry.txt` | Production v2, staging v2, version précédente v1 |

## Étape 9 : boucle de vie (feedback simulé)

Statut : scénarios 1 à 3 exécutés les 2026-12-21 et 2026-12-24 ; sorties dans `evidence/step9/`. Les captures d'écran de Prometheus sont dans `evidence/step9/rollback/`. La répétition à blanc faite pendant le développement n'est **pas** une preuve (#66). Tout le feedback est **simulé** (#23, #25).

| Exigence | Fichier | Commande | Résultat attendu | Capture |
|---|---|---|---|---|
| Planchers de la gate rouverts avant tout candidat (#59) | `configs/gate.yaml`, `decisions/decisions.md` | lecture | 0.68 / 0.38 / 0.38, tolérance 0.015 | — |
| Outils testés sans MLflow ni API | `evidence/step9/make_test_output.txt` | `make lint test-data test-model` | verts | `evidence/step9/make_test_output.txt` |
| Export de Hamza valide (contrat §9) (#60) | `evidence/step9/<scénario>/feedback_csv.txt` | `make feedback-csv SCENARIO=<scénario>` | `PASSED` | `evidence/step9/rollback/feedback_csv.txt` |
| Jeu de réentraînement + manifeste (#61) | `evidence/step9/<scénario>/retrain_set.txt` | `make retrain-set SCENARIO=<scénario>` | lignes train + feedback, SHA256, 0 label différent (nominal) | `evidence/step9/degraded/retrain_set.txt`, `evidence/step9/promotion/retrain_promotion_manifest.json`, `evidence/step9/degraded/retrain_degraded_manifest.json` |
| Estimation hors-échantillon avant la gate (#62) | `evidence/step9/<scénario>/cv_estimate.json` | `make retrain-cv SCENARIO=<scénario>` | métriques CV vs production | `evidence/step9/promotion/cv_estimate.json`, `evidence/step9/degraded/cv_estimate.json` |
| Scénario 1 : candidat promu en `staging` (#64) | `evidence/step9/promotion/` | `make retrain SCENARIO=promotion` puis `make promote SCENARIO=promotion` | gate `PASSED`, carte avec section 10, tags de scénario | `evidence/step9/promotion/gate_report.md`, `evidence/step9/promotion/model_card.md`, `evidence/step9/promotion/show_registry_after.txt`, `evidence/step9/promotion/release_log.md` |
| Scénario 2 : candidat dégradé rejeté (#62) | `evidence/step9/degraded/` | `make retrain SCENARIO=degraded` | gate `REJECTED`, registre inchangé, ligne « rejetée » dans `reports/acceptance_log.md` | `evidence/step9/degraded/gate_report.md`, `evidence/step9/degraded/show_registry_after.txt`, `evidence/step9/degraded/acceptance_log.md` |
| Scénario 3 : rollback manuel (#65) | `evidence/step9/rollback/` | alerte, décision, `rollback.py`, `show_registry --expect`, `scripts/feedback_metrics.py` | `production` revenue à la version précédente | `evidence/step9/rollback/rollback.txt`, `evidence/step9/rollback/show_registry_after.txt`, `evidence/step9/rollback/feedback_metrics.txt`, `evidence/step9/rollback/alerte_firing.png` |
| `dvc status` propre | `evidence/step9/dvc_status.txt` | `dvc status` | `Data and pipelines are up to date` | `evidence/step9/dvc_status.txt` |


## Hamza — Étape 15 : finalisation, intégration et reproductibilité

Les corrections de finalisation portent sur le contrat d'export et de rejeu, la protection des versions rétrogradées, l'initialisation locale et le démarrage de bout en bout. Les preuves des scénarios historiques restent inchangées : la numérotation des versions dépend du registre MLflow local.

### Intégration et commandes reproductibles

| Exigence | Implémentation / fichier | Commande ou contrôle | Résultat attendu / preuve |
|---|---|---|---|
| Export depuis l'image de l'API | `docker/api/Dockerfile`, `scripts/export_feedback.py`, `serving/export_feedback.py`, `Makefile` | `make export-feedback FEEDBACK_CONTAINER=api FEEDBACK_OUTPUT=data/feedback/production_export.csv` | Exécution dans le conteneur choisi ; CSV en lecture seule, 25 colonnes, timestamp du feedback, ancien export conservé en cas d'erreur |
| Nommage du lot (#70) | `scripts/replay_feedback.py`, contrats, README | `make test-api` et rejeu de `feedback_retrain` | Nouveaux journaux au nom canonique ; ancien `feedback_train` accepté ; archives historiques intactes |
| Refus de republication (#71) | `scripts/release.py`, `tests/api/test_release.py`, preuves du rollback de Brahim dans `evidence/step9/rollback/` | Tests de release avec candidat `rolled_back=true` | Refus sans modification de production ; après retrait de staging, démarrage possible avec production valide |
| Configuration locale reproductible | `scripts/init_environment.py`, `.env.example`, `Makefile` | `make init-env` (deux exécutions), tests API | Dossiers et secrets locaux générés ; valeurs existantes conservées ; fichier de jeton avant le montage Docker |
| Installation conditionnelle | `Makefile`, `requirements.txt` | `make setup-if-needed` | Venv et dépendances installés si nécessaires ; réutilisation si empreinte et dépendances conformes |
| Point d'entrée complet | `scripts/start_project.py`, `Makefile` | `make start` | Initialisation, vérification SHA256, MLflow, pipeline et gate si nécessaire, promotion staging, smoke test, release, monitoring |
| Refus de démarrage non conforme | `scripts/start_project.py`, tests de démarrage dans `tests/api/` | `make test-api` | Candidat rejeté, modèle non conforme, reprise incohérente : arrêt sans contournement de la gate |
| Documentation consolidée | `README.md`, `docs/runbook.md`, `docs/rapport.md`, `docs/contract_api.md` | Relecture croisée | Procédures actuelles, seuils, limites et responsabilités explicites |

### Validation sur clone neuf (partie F)

Dossier : `evidence/hamza/step15/fresh-install/`. La partie F a été déclarée terminée par Hamza. Les résultats précis (commit, numéros de version, nombre de versions, valeurs de métriques) sont ceux des logs du clone neuf ; ils ne doivent pas être déduits des versions historiques des autres registres. Les noms de fichiers explicitement connus sont donnés ci-dessous ; pour les autres contrôles, identifier les traces correspondantes dans ce dossier avant le rendu.

| Exigence | Commande / vérification | Résultat à vérifier dans les traces | Preuve à consulter |
|---|---|---|---|
| Commit testé et isolation du clone | `git rev-parse HEAD`, nouveau `COMPOSE_PROJECT_NAME` | Même commit que la branche testée ; aucun état initial réutilisé (venv, fichiers locaux, données DVC, registre) | `tested_commit.txt` et traces du clone |
| Premier démarrage | `make start` | Initialisation, gate acceptée, staging puis release, services disponibles | `fresh_startup.txt` |
| Échec d'installation initial | Première exécution de `make start` | Échec pip avant le pipeline : résolution DNS et paquet aiohttp non trouvé ; aucun contournement de gate | `fresh_startup_attempt1_failed.txt` si conservé |
| Disponibilité et version réelle | `make status`, GET `/health`, inspection MLflow | Six services démarrés ; API prête, modèle réel en production, alias et version cohérents | Sorties de statut, santé et registre du clone |
| Traçabilité du modèle | Téléchargement MLflow de `model_card.md` et `reference_distribution.json` par alias production | Les deux artefacts sont accessibles ; verdict et métriques du candidat archivés | Artefacts et rapports copiés dans le dossier du clone neuf |
| Contrat et smoke test | `python -m scripts.smoke_test --url http://localhost:8000 --alias production --expected-version <version réelle>` | Prédictions conformes, entrée invalide rejetée, smoke test réussi | Sortie du smoke test du clone |
| Idempotence de démarrage | Seconde exécution de `make start` ; comparaison du registre avant/après | Réutilisation du modèle servi ; nombre de versions et alias inchangés | Logs de relance et instantanés du registre |
| Reprise sans staging | Retrait de staging dans le registre de test uniquement, puis `make start` | Modèle réel de production réutilisé ; aucune nouvelle version | Logs et instantanés du registre isolé |
| Préservation du projet initial | Arrêt du projet de test sans suppression de volumes, reprise du projet initial | État du registre initial conservé ; API et monitoring disponibles | Instantanés avant/après et état de santé du projet initial |

### Correspondance avec les livrables d'évaluation

| Livrable | Où vérifier |
|---|---|
| 1. Dépôt reproductible et démarrage unique | README, Makefile, étape 15 et preuve du clone neuf |
| 2. Chaîne de données et d'expérimentation | DVC, configs, MLflow, `reports/`, `evidence/step1/` à `evidence/step7/` |
| 3. Qualité et barrière avec échec contrôlé | `evidence/step1/`, `evidence/step5/`, `evidence/step9/degraded/` |
| 4. API, registre, packaging, CI et release | `serving/`, `docker/`, `.github/workflows/`, `evidence/hamza/step2/` à `step8/`, `evidence/step8/` |
| 5. Monitoring, dérive, alertes et décisions | `monitoring/`, `docs/runbook.md`, `evidence/hamza/step11/` à `step14/` |
| 6. Feedback, promotion, refus et retour arrière | `scripts/`, `evidence/step9/`, `evidence/hamza/step10/`, `evidence/hamza/step14/scenarios/` |
| 7. Rapport et preuves | `docs/rapport.md`, `decisions/decisions.md`, présente matrice ; supports de soutenance à relire ensemble |

Le rollback automatique réel réussi n'est pas revendiqué : la preuve de réversibilité réelle est manuelle ; les tests du contrôleur automatique sont simulés, et le refus de l'alerte de simulation a été observé de bout en bout.
