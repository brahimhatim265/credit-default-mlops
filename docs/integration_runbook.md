# Runbook d'intégration : le vrai modèle dans le service (étape 8)

Public : A (modèle, registre) et B (service). Objectif : remplacer le modèle factice (version 1, `dummy=true`) par le modèle validé, **sans rien casser**, et le prouver. Références : décisions #18, #19, #20, #24, #40 à #42, #54 à #58 ; `docs/contract_model.md` v1.3 ; `docs/contract_api.md`.

**À savoir avant de commencer.**

- **Le registre MLflow est local à chaque machine** (volume Docker). Toute la procédure se fait sur **une seule machine** : celle qui héberge le service (API + MLflow). Le promu doit y avoir un alias `staging`, sinon `release.py` refuse (« alias staging not found », déjà observé dans `reports/release_log.md`).
- Les numéros de version dépendent du registre de la machine (4 sur celle de A ; sur un registre neuf : 1 = factice, 2 = candidat). On lit la vraie valeur avec `show_registry`, on ne la suppose pas.
- Les commandes ci-dessous viennent des `Makefile`, `README.md` et scripts du dépôt ; une commande absente est marquée « à compléter par B ». Tout se lance depuis la racine du dépôt, `.venv` activé.
- Les outils de A (`show_registry`, `check_model_contract`, `verify_integration`) ne modifient ni alias, ni tag, ni base. Ils renvoient le code de sortie 1 si une vérification échoue, avec son nom et les valeurs. Les dossiers de preuves sont dans `evidence/step8/` (`mkdir -p evidence/step8`).

## 1. Prérequis

1. `git checkout main && git pull` : les PR des étapes 6 et 7 sont fusionnées, le code de B (`serving/`, `docker/`, `scripts/release.py`, `scripts/smoke_test.py`) est présent. Le script `scripts/rollback.py` n'existe pas encore dans le dépôt (voir 7).
2. `make setup && source .venv/bin/activate`.
3. **Image de l'API = mêmes versions que `requirements.txt`** : le Dockerfile (`docker/api/Dockerfile`) installe le **même** `requirements.txt` (donc `skops==0.16.0`), copie `common/`, `serving/` et `configs/thresholds.yaml`. **B confirme sur l'image construite** (commande proposée par A, à valider par B) :
   ```bash
   docker compose -f docker/docker-compose.yml exec -T api python -c "import sys, sklearn, pandas, numpy, mlflow, skops, common; print(sys.version.split()[0], sklearn.__version__, pandas.__version__, numpy.__version__, mlflow.__version__, skops.__version__, common.__file__)"
   ```
   Attendu : Python 3.11.x, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.4.6, MLflow 3.18.0, skops 0.16.0, `common` importable.
4. `.env` (non versionné) contient `ADMIN_TOKEN` **non vide** (`release.py` s'arrête sinon) et `MODEL_ALIAS=production`.

## 2. Registre : candidat promu jusqu'à `staging` (A)

```bash
make mlflow-up
make pipeline          # prépare, entraîne, gate, audit, model card (code 1 si le candidat est rejeté)
make promote           # enregistre la version et pose l'alias staging (jamais production)
python -m scripts.show_registry --output evidence/step8/show_registry_before.txt
```

Si le registre de cette machine n'a pas de version `production` : `make dummy-model` d'abord (version 1, alias `production`, `dummy=true`).
**Preuve « avant »** : `show_registry_before.txt` montre `production` sur la version factice, `staging` sur le candidat avec `gate_status = passed`.

## 3. Conformité du modèle (A)

```bash
python -m scripts.check_model_contract --alias staging --sql serving/init_db.sql --output evidence/step8/check_model_contract.txt
```

Doit finir par `RESULT: PASSED`. Il contrôle : signature, Pipeline (un seul, pas de `lambda`, `clean_education`, pas de `class_weight`), exemple du contrat, `EDUCATION` 0/5/6 = 4, fichiers `model_card.md` et `reference_distribution.json`, tags et paramètres (les seuils du run doivent être ceux de `configs/thresholds.yaml`, sinon avertissement), **environnement enregistré avec le modèle = `requirements.txt`**, chargement en processus neuf et schéma SQL (fichier texte). Un `FAIL` « version-skew » = une bibliothèque diffère : ne pas continuer, réentraîner dans l'environnement du dépôt. L'option `--legacy` (absence de carte et de fichier de référence signalée comme attendue) n'est utile que si l'alias porte une version d'avant l'étape 7 ; le modèle factice est reconnu seul grâce à `dummy=true`. On ne déplace jamais un alias pour contrôler une ancienne version.

## 4. Service sur `production` = modèle factice (B), preuve « avant »

```bash
make up                # mlflow + api (docker compose up -d --build mlflow api)
curl -s http://localhost:8000/health | tee evidence/step8/health_before.json
python -m scripts.verify_integration --expect-alias production --output evidence/step8/verify_before
```

Attendu : `/health` donne `model_version` = version du factice (1) et `model_alias = production`. `verify_before.txt` : `PASSED`.

## 5. Release (B)

Démarrer l'instance de test de fumée (README, section « Mise en production contrôlée ») puis lancer `release.py` :

```bash
docker compose -f docker/docker-compose.yml run -d --rm --no-deps --name api-staging -p 8001:8000 -e MODEL_ALIAS=staging -e LOG_PREDICTIONS=false -e DATABASE_PATH=/app/data/serving/staging-test.db api
python -m scripts.smoke_test --url http://localhost:8001 --alias staging 2>&1 | tee evidence/step8/smoke_test_output.txt
python -m scripts.release --tracking-uri http://localhost:5000 --staging-url http://localhost:8001 --production-url http://localhost:8000 2>&1 | tee evidence/step8/release_output.txt
docker stop api-staging
cp reports/release_log.md evidence/step8/release_log.md
```

Attendu : `SMOKE TEST: PASSED`, `RELEASE: SUCCESS — v1 -> v<promue>`, une ligne `SUCCESS` dans `release_log.md`. (`release.py` refait lui-même le test de fumée sur l'instance `staging` ; le lancer avant sert de preuve séparée.)

## 6. Preuves « après » (A, avec B)

```bash
python -m scripts.show_registry --output evidence/step8/show_registry_after.txt
curl -s http://localhost:8000/health | tee evidence/step8/health_after.json
python -m scripts.verify_integration --expect-alias production --output evidence/step8/verify_after
python -m scripts.check_model_contract --alias production --sql serving/init_db.sql --output evidence/step8/check_model_contract_production.txt
```

À constater (pas à supposer) :

- `show_registry_after.txt` : alias `production` sur la version promue, tag `previous_production_version` = version factice sur cette version, alias `staging` cohérent, **aucun changement** sur les autres versions (comparer avec « avant »).
- `health_after.json` : `model_version` = version promue (et non plus celle du factice), `model_alias = production`, `model_loaded = true`.
- `verify_after.txt` : `PASSED`, écart maximal API/local ≤ 1e-6, décisions conformes aux seuils, 422 conformes. La réponse complète d'un `/predict` (avec `request_id` et `thresholds`) est dans `verify_after.json` (clé `predict_example`) et en bas de `verify_after.txt`.
- **Ligne dans `predictions`** (21 features + `model_version` correct) : **à compléter par B** (sa commande ou son export ; A ne lit jamais `serving.db`, décision #42).

## 7. Ce qu'on archive et ce qu'on ne fait pas

- Archiver dans `evidence/step8/` : `show_registry_before/after.txt`, `check_model_contract*.txt`, `verify_before/after.txt` et `.json`, `health_before/after.json`, `smoke_test_output.txt`, `release_output.txt`, `release_log.md`, sortie de `make lint test-data test-model`. **Captures à ajouter** : registre MLflow (alias `production` + tag `previous_production_version`), `/health` avant/après, un `/predict` (documentation interactive `http://localhost:8000/docs`), ligne de `predictions` (côté B).
- **Ne pas tester le rollback ici** (décision #57) : la version précédente de cette première release est le **modèle factice**. Le rollback se démontre après une seconde release (étape 9).

## 8. Rappel pour B : les vérifications ont écrit dans `predictions`

Chaque `/predict` en 200 de `verify_integration` (environ 30 par exécution, deux exécutions : avant et après) a écrit une ligne dans `predictions` de l'instance de production (décision #56) : elles entrent dans la fenêtre glissante du PSI et dans `model_decisions_total`. Le rapport donne le nombre exact (« These calls wrote N lines »). B vide la base ou ignore ces lignes **avant** le rejeu de l'étape 9. Les requêtes rejetées (422) n'écrivent rien.

## 9. Cas d'échec connus

| Symptôme | Cause probable | Que faire |
|---|---|---|
| `release.py` : « alias staging not found » | `make promote` fait sur une autre machine (registre local) | Refaire 2 sur la machine qui héberge le service |
| MLflow injoignable | URL de WSL dans un conteneur ou l'inverse | WSL : `http://localhost:5000` ; conteneur : `http://mlflow:5000` (l'API la reçoit de `docker-compose.yml`) |
| `check_model_contract` : `version-skew` | Bibliothèque différente entre l'entraînement et `requirements.txt` | `pip install -r requirements.txt` dans `.venv`, puis `make pipeline-force` et `make promote` |
| `/health` 503 ou `reload_failed` | `common/` ou `skops` absent de l'image, ou signature incompatible | `docker compose -f docker/docker-compose.yml logs api` ; reconstruire l'image (`make up`) ; **l'ancien modèle reste en service : c'est voulu** |
| `/health` affiche encore l'ancienne version | Rechargement non fait ou échoué | Regarder `release_output.txt` et `release_log.md` (`RECOVERED` = ancienne version restaurée) |
| Écart API/local > 1e-6 | Environnement différent (versions, `common/`) | Comparer les versions (3.3) et `common/` de l'image ; ne pas ignorer |
| Décision incohérente avec les seuils | L'API lit un autre fichier de seuils | Comparer `configs/thresholds.yaml` et `/app/configs/thresholds.yaml` dans l'image |
| Avertissement « seuils du run ≠ `thresholds.yaml` » | Candidat entraîné avec d'autres seuils | Réentraîner (`make pipeline-force`) avant de promouvoir |
