# credit-default-mlops

<!-- presentation:start -->
> Cycle de vie MLOps d'un modèle de risque de crédit : données tracées, pipeline reproductible, barrière de qualité avant toute promotion, service FastAPI, monitoring et retour arrière. **Rapport complet : [`docs/rapport.md`](docs/rapport.md).**

## Présentation

**Le projet.** Pour chaque demande de crédit, le service estime la probabilité que le client fasse défaut le mois suivant, puis décide : **accepter**, **faire examiner** par un analyste, ou **refuser**. Le modèle (HistGradientBoosting) est entraîné sur le jeu public UCI *Default of Credit Card Clients*. Le but n'est pas la meilleure prédiction, mais la maîtrise du **cycle de vie** : entraînement reproductible, promotion contrôlée, surveillance et retour arrière.

```
 données brutes (UCI, SHA256) ─► make pipeline (DVC) : prepare ─► split ─► reference ─► train ─► gate ─► audit ─► model_card
                                                                                    │          │
                                                                  MLflow : runs, métriques, registre (alias staging / production)
                                                                                               │
          promote.py (gate réussie ─► staging) ─► release.py (test de fumée ─► production) ─► API FastAPI (/predict, /feedback, /health, /metrics)
                                                                                               │
                                                  Prometheus ─► Grafana · Alertmanager ─► webhook de décision ─► rollback.py
```

**Démarrer en trois commandes** (depuis WSL2, à la racine du dépôt ; Docker requis) :

```bash
make setup && source .venv/bin/activate   # environnement Python verrouillé
make mlflow-up                             # serveur MLflow (suivi + registre) : http://localhost:5000
make pipeline                              # données -> modèle -> barrière de qualité -> audit -> fiche du modèle
```

Pour le service et la surveillance : `make up` (API), puis `make monitoring-up` (Prometheus, Grafana, Alertmanager). Les trois démonstrations de la barrière de qualité : `make demo-nominal`, `make demo-fail-gate`, `make demo-fail-data`. Contrôles : `make lint test-data test-model test-api`.

**Organisation du dépôt.**

| Dossier | Contenu |
|---|---|
| `data/` | données brutes versionnées (non modifiées), sorties du pipeline |
| `pipelines/`, `common/` | découpage, entraînement, barrière de qualité, audit d'équité, fiche du modèle ; prétraitement partagé avec l'API |
| `configs/` | seuils de décision, coûts, valeurs de la barrière de qualité (sources uniques) |
| `scripts/` | promotion, mise en production, retour arrière, rejeu du feedback, simulation de dérive, vérifications |
| `serving/`, `docker/`, `monitoring/` | API, conteneurs, Prometheus, Grafana, Alertmanager, webhook |
| `tests/` | tests de données, de modèle et d'API |
| `reports/`, `evidence/` | rapports générés ; preuves (index : `evidence/matrix.md`) |
| `docs/`, `decisions/` | documentation et rapport ; journal de bord technique du binôme |

**Qui a fait quoi.** Brahim : données, modèle, registre, barrière de qualité, audit d'équité. Hamza : API, conteneurs, intégration continue, monitoring, scripts de mise en production et de retour arrière.

**À savoir.** Le feedback et les dérives sont **simulés** ; le retour arrière démontré est manuel. Détails et limites : section 11 du rapport.
<!-- presentation:end -->

## Données

- Jeu de données : UCI « Default of Credit Card Clients » (Yeh, 30 000 clients, Taïwan, 2005), licence CC BY 4.0. Source : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (téléchargé le 2026-12-02).
- Fichier brut `data/raw/default of credit card clients.xls`, versionné dans Git et **non modifié**. SHA256 : `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (vérifiable avec `cd data/raw && sha256sum -c SHA256SUMS`).
- Citation : Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the predictive accuracy of probabilistic estimates of default of credit card clients.* Expert Systems with Applications, 36(2), 2473-2480.
- Détails des colonnes et pièges connus : `docs/data_dictionary.md`. Préparation : `make pipeline`.

## Données et pipeline

Section de la personne A (données, pipeline, modèle, registre). Les commandes se lancent depuis la racine du dépôt.

**Prérequis.** WSL2 (Ubuntu), Docker (MLflow tourne dans un conteneur, `docker compose`), Python 3.11. Dépendances : un seul `requirements.txt` verrouillé.

**Installation et MLflow.**
```bash
make setup && source .venv/bin/activate   # environnement virtuel + dépendances
make mlflow-up                             # serveur MLflow sur http://localhost:5000
```

**Lancer le pipeline.** `make pipeline` vérifie que MLflow répond, lance `dvc repro` (DVC ne recalcule que les étapes dont une entrée a changé), puis affiche le verdict de la quality gate. La commande se termine en erreur (code 1) si le candidat est rejeté : le pipeline est alors allé jusqu'au bout et c'est le candidat qui est refusé. `make pipeline-force` relance toutes les étapes (nouveau candidat).

| Étape DVC | Entrées principales | Sorties |
|---|---|---|
| `prepare` | fichier brut `data/raw/*.xls` (SHA256 vérifiée) | `data/processed/prepared.csv`, `data/audit/audit_columns.csv` |
| `split` | `prepared.csv` | `train.csv`, `test.csv`, `feedback_retrain.csv`, `feedback_monitor.csv` |
| `reference` | `train.csv` | `data/processed/reference_distribution.json` (distribution de référence de la dérive) |
| `train` | `train.csv`, `params.yaml`, `reference_distribution.json` | un run MLflow (expérience `credit-default`), `reports/train_metrics.json` (métriques `cv_*` out-of-fold), `reports/last_train_run.json` (identifiant du run, non versionné) |
| `gate` | le run, `test.csv`, `configs/gate.yaml` | `reports/gate_metrics.json` (verdict et métriques sur le test), `reports/gate_report.json` et `.md` |
| `audit` | le run, `gate_metrics.json`, `test.csv`, `data/audit/audit_columns.csv` | `reports/fairness_table.csv`, `reports/fairness_report.md` |
| `model_card` | `gate_metrics.json`, `gate_report.json`, rapports, `fairness_table.csv` | `reports/model_card.md` |

Le jeu de test n'est lu que par la gate, une seule fois par candidat (et, pour décrire le modèle déjà choisi, par l'audit d'équité, voir plus bas). Le modèle final se règle dans `params.yaml` (`train.model_type`) ; il a été choisi sur le train seulement (`make compare-models`, rapport `reports/model_comparison.md`, décision #5 du journal).

**Audit d'équité et model card (étape 7, innovation de A).** `make audit` (ou `make pipeline`) produit `reports/fairness_table.csv` et `reports/fairness_report.md` : pour les groupes `SEX` et les tranches d'`AGE`, effectifs, taux d'acceptation automatique, d'examen et de refus, taux de faux refus et rappel, avec intervalles de Wilson à 95 %, écarts entre groupes et limites écrites. L'audit est **descriptif** : il ne conclut ni à l'équité ni à la discrimination et ne modifie ni modèle, ni seuils, ni gate. `SEX` et `MARRIAGE` ne servent qu'à lui (jamais dans le modèle, l'API ou la base). `make model-card` (ou `make pipeline`) génère `reports/model_card.md` à partir des fichiers du dépôt, sans chiffre saisi à la main. Si la gate rejette le candidat, les deux étapes écrivent des fichiers explicites « non produit » (même nom, aucun faux résultat).

**Graines.** Toutes les graines valent 42 : découpage des données, validation croisée, modèles (`random_state`) et bootstrap de la comparaison des modèles. Deux exécutions complètes avec les mêmes données donnent les mêmes métriques (`reports/train_metrics.json` et `reports/gate_metrics.json`).

**Où sont les rapports (`reports/`).** `model_comparison.md` (choix du modèle), `threshold_report.md` (coûts, seuils, zones), `calibration_report.md`, `gate_report.md` (verdict de la gate), `fairness_report.md` et `fairness_table.csv` (audit d'équité), `model_card.md` (model card), `acceptance_log.md` (journal des promotions). Le format du fichier de référence de la dérive, à l'usage de la personne B, est dans `docs/reference_distribution_format.md`.

**Promouvoir un candidat.** `make promote` prend le dernier candidat entraîné. Si la gate l'a déjà évalué (étape DVC `gate`), son verdict est réutilisé après vérification ; un candidat rejeté ou un verdict incohérent est refusé. **La model card est obligatoire** : `promote.py` vérifie que `reports/model_card.md` correspond au run (même empreinte du test, même type de modèle, mêmes métriques de test) et refuse sinon (« lance `make audit` et `make model-card` »). Un candidat accepté est enregistré dans le registre (`credit_default_model`) avec l'alias `staging`. L'alias `production` n'est jamais modifié par ce script.

**Registre.** Le registre MLflow est celui du serveur local (`http://localhost:5000`). Chaque version enregistrée à partir de l'étape 6 contient `reference_distribution.json`, et à partir de l'étape 7 aussi `model_card.md`, dans le dossier de son modèle (voir `docs/reference_distribution_format.md` pour le téléchargement par alias).

**Les trois démos** (décrites à l'étape 5, voir `scripts/demo.py`) : `make demo-nominal` (un candidat valide passe la gate, l'audit et la carte, puis atteint `staging`), `make demo-fail-data` (un fichier invalide arrête le pipeline avant tout entraînement), `make demo-fail-gate` (un candidat volontairement mauvais est rejeté par la gate).

**Limites connues.**
- Le feedback est simulé (rejeu du lot de 15 %), il ne vient pas de vrais clients.
- Le registre MLflow est local à chaque machine : un autre clone ne voit pas les versions enregistrées ici.
- Les valeurs de la gate ont été fixées avec la régression logistique (étape 4) ; elles n'ont pas été modifiées pour le modèle final.
- La gate n'évalue jamais deux fois le même candidat : après un changement de `gate.py` ou de `configs/gate.yaml`, il faut `make pipeline-force`.
- Tant que la version en `production` est le modèle factice, la condition 1 de la gate (comparaison avec la production) est sautée.
- Les versions 1 et 2 du registre, enregistrées avant l'étape 6, n'ont pas le fichier de référence ; les versions 1 à 3 n'ont pas `model_card.md` (le dossier d'un modèle enregistré ne se modifie pas : il faut un nouveau candidat).
- L'audit d'équité est léger : deux variables de groupe, un seul jeu de test, pas d'analyse croisée ; ses limites sont écrites dans `reports/fairness_report.md`.


## Déploiement Docker de l'API (Hamza)

### Prérequis

- WSL2 / Ubuntu
- Docker Desktop avec intégration WSL2
- Docker Compose
- Fichier `.env` local configuré

### Démarrage

```bash
make mlflow-up
make up
```

### Vérification

```bash
docker compose -f docker/docker-compose.yml ps
curl http://localhost:8000/health
```

Documentation Swagger :

http://localhost:8000/docs

### Logs

```bash
make api-logs
```

### Arrêt

```bash
make down
```

### Export des feedbacks

L'export des feedbacks est réalisé en lecture seule depuis
le conteneur sélectionné, conformément à la décision #42
relative au fonctionnement de SQLite en mode WAL.

#### Export depuis la production

```bash
make export-feedback \
    FEEDBACK_CONTAINER=api \
    FEEDBACK_OUTPUT=data/feedback/production_export.csv
```

#### Export depuis une instance de simulation

```bash
make export-feedback \
    FEEDBACK_CONTAINER=api-feedback-simulation \
    FEEDBACK_OUTPUT=data/feedback/simulation_export.csv
```

Le fichier CSV contient exactement 25 colonnes :

- Identifiant de la requête (`request_id`).
- Les 21 variables d'entrée.
- Label réel (`default`).
- Version du modèle (`model_version`).
- Horodatage du feedback (`timestamp`).

Les deux points d'entrée d'export utilisent une implémentation
commune.

En cas d'échec de l'export, le fichier CSV existant est préservé.

### Configuration

- `MODEL_ALIAS` : alias MLflow chargé.
- `LOG_PREDICTIONS` : active ou désactive la journalisation.
- `ADMIN_TOKEN` : jeton de rechargement administrateur.
- `MLFLOW_TRACKING_URI` : URI MLflow, automatiquement
  configurée à `http://mlflow:5000` dans Docker.
- `DATABASE_PATH` : chemin SQLite dans le conteneur.

## Mise en production contrôlée du modèle

La mise en production repose sur les alias `staging` et
`production` du registre MLflow, conformément à la décision #40.

### Conditions de mise en production

- Le candidat possède l'alias `staging`.
- Le candidat possède le tag `gate_status=passed`.
- Le candidat n'est pas un modèle factice.
- Les tests de fumée sont concluants.

### Démarrage des services

```bash
docker compose -f docker/docker-compose.yml up -d mlflow api
```

### Démarrage de l'instance temporaire staging

```bash
docker compose -f docker/docker-compose.yml run \
    -d --rm --no-deps \
    --name api-staging \
    -p 8001:8000 \
    -e MODEL_ALIAS=staging \
    -e LOG_PREDICTIONS=false \
    -e DATABASE_PATH=/app/data/serving/staging-test.db \
    api
```

L'instance staging permet de tester le modèle candidat sans
polluer la base de prédictions de production.

### Exécution des tests de fumée

```bash
python -m scripts.smoke_test \
    --url http://localhost:8001 \
    --alias staging
```

### Mise en production

```bash
python -m scripts.release \
    --tracking-uri http://localhost:5000 \
    --staging-url http://localhost:8001 \
    --production-url http://localhost:8000
```

Le script de mise en production :

1. Vérifie l'existence et la validation du candidat staging.
2. Exécute les tests de fumée.
3. Enregistre la version précédente dans le tag
   `previous_production_version`.
4. Déplace l'alias production vers le candidat.
5. Recharge le modèle via `/admin/reload`.
6. Restaure l'ancienne version en cas d'échec du déploiement.
7. Journalise le résultat dans `reports/release_log.md`.

Le jeton d'administration est lu depuis la variable
d'environnement `ADMIN_TOKEN` ou le fichier `.env`.

### Arrêt de l'instance staging

```bash
docker stop api-staging
```

### Tests automatisés

```bash
pytest tests/api/test_release.py -v
```

### État de validation

L'implémentation et la validation opérationnelle de la mise
en production contrôlée sont terminées.

L'intégration du modèle réel a été réalisée sur
l'environnement local de Brahim.

Les résultats obtenus sont les suivants :

- Tests de fumée du candidat staging : PASSED.
- Mise en production : SUCCESS, version 1 vers version 4.
- Vérification de /health avant et après le déploiement.
- Cohérence entre l'alias production et le modèle servi.
- Conservation de previous_production_version = 1.
- Vérification de la cohérence des probabilités entre
  l'API et le modèle local sur 28 observations, avec un
  écart maximal affiché de 0,000000.

Le scénario de refus en l'absence d'un candidat staging
a également été validé sur l'environnement de Hamza.

Les preuves sont disponibles dans evidence/hamza/step7/
et evidence/step8/.

## Intégration continue (CI)

Le projet utilise GitHub Actions pour automatiser les
vérifications de qualité, conformément à la décision #37.

Le workflow est défini dans `.github/workflows/ci.yml`.

### Déclenchement

La CI est exécutée automatiquement :

- À chaque push sur main.
- À chaque Pull Request vers main.
- Lors d'un déclenchement manuel.

### Contrôles automatisés

| Job | Objectif |
|---|---|
| Lint | Vérification du code avec Ruff |
| Data and Model Tests | Validation des données et du modèle |
| API Tests | Tests du service de prédiction et du cycle de vie |
| Docker Build | Validation Compose et construction de l'image API |

### Exécution locale

Les mêmes contrôles peuvent être exécutés localement :

```bash
make lint
make test-data
make test-model
make test-api
```

Ou avec une seule commande :

```bash
make test
```

Validation Docker Compose :

```bash
docker compose -f docker/docker-compose.yml config --quiet
```

Construction de l'image :

```bash
docker compose -f docker/docker-compose.yml build api
```

### Reproductibilité

- Python 3.11.
- Dépendances verrouillées dans requirements.txt.
- Utilisation des fixtures de test versionnées.
- Aucun serveur MLflow externe nécessaire en CI.
- Jeton d'administration factice pour les tests.
- Cache des dépendances pip.

### Limites

La CI ne déclenche pas l'entraînement complet du modèle.

Elle ne publie pas l'image Docker et ne déploie pas
automatiquement le modèle en production.

La mise en production reste contrôlée par les scripts
promote.py et release.py.

Les preuves d'exécution sont disponibles dans
evidence/hamza/step8/.

### Politique de fusion

La branche main est protégée.

Les quatre jobs de la CI doivent réussir et une revue
de code est obligatoire avant toute fusion.

## Rejeu du feedback et simulation de dérive

Le projet permet de simuler la réception de labels réels à partir de deux lots historiques distincts :

- `feedback_retrain` : lot destiné au réentraînement.
- `feedback_monitor` : lot destiné à la surveillance des performances et des dérives.

Le nom historique `feedback_train` reste accepté pour assurer la rétrocompatibilité. Les nouveaux journaux utilisent le nom canonique `feedback_retrain`.

### Instance de simulation isolée

Chaque scénario utilise une base SQLite distincte afin
de préserver la traçabilité des prédictions de production.

```bash
RUN_ID=$(python -c 'import uuid; print(uuid.uuid4().hex[:12])')

docker compose -f docker/docker-compose.yml run \
    -d --rm --no-deps \
    --name api-feedback-simulation \
    -p 127.0.0.1:8002:8000 \
    -e MODEL_ALIAS=production \
    -e LOG_PREDICTIONS=true \
    -e MONITORING_FEEDBACK_ENABLED=true \
    -e DRIFT_REFERENCE_PATH= \
    -e DATABASE_PATH="/app/data/serving/simulation-${RUN_ID}.db" \
    api
```

L'instance de simulation utilise une base SQLite indépendante pour chaque scénario.

La variable `MONITORING_FEEDBACK_ENABLED=true` active le calcul du rappel et du score de Brier à partir des feedbacks.

La distribution de référence est récupérée depuis le modèle enregistré dans MLflow, sans utiliser de fixture de test.

Le monitoring des feedbacks reste désactivé par défaut sur l'instance de production.

Les alertes issues d'une simulation ne peuvent pas déclencher un rollback de production.

### Rejeu du feedback

```bash
python -m scripts.replay_feedback \
    --input data/processed/feedback_retrain.csv \
    --batch feedback_retrain \
    --url http://localhost:8002
```

Les observations sont envoyées successivement aux routes
/predict et /feedback.

Un journal distinct est créé pour chaque rejeu avec les
colonnes batch, ID, request_id et timestamp.

### Export en lecture seule

```bash
make export-feedback \
    FEEDBACK_CONTAINER=api-feedback-simulation \
    FEEDBACK_OUTPUT=data/feedback/feedback_retrain_export.csv
```

L'export est exécuté depuis le conteneur API, en lecture
seule, conformément à la décision #42 relative au WAL.

Le fichier CSV contient les 21 features, le label réel,
la version du modèle, le request_id et le timestamp.

L'ID source est récupérable via le journal de rejeu.

### Simulation stable

```bash
python -m scripts.simulate_drift \
    --scenario stable \
    --input chemin/vers/feedback_monitor.csv \
    --seed 42
```

### Simulation de concept drift

```bash
python -m scripts.simulate_drift \
    --scenario concept \
    --input chemin/vers/feedback_monitor.csv \
    --fraction 0.40 \
    --seed 42
```

La simulation inverse une fraction configurable des labels sans modifier les features.

Les données dégradées sont réservées au monitoring et ne doivent pas être intégrées au lot de réentraînement.

Avant chaque nouveau scénario, exporter les résultats, archiver le journal de rejeu, arrêter le conteneur temporaire et créer une nouvelle instance avec une base distincte.

```bash
docker stop api-feedback-simulation
```

### Limites

Les feedbacks historiques et les dérives sont simulés.

Le scénario de concept drift ne représente pas une dérive réellement observée dans un environnement bancaire.

La détection automatique de dérive et le déclenchement des alertes seront implémentés dans les étapes de monitoring.

# Runbook d'exploitation — Credit Default MLOps

## 1. Retour arrière du modèle

### Objectif

Restaurer la version précédente du modèle en cas de dégradation confirmée des performances ou d'incident lié à une nouvelle mise en production.

### Conditions de déclenchement

- Dégradation confirmée des performances du nouveau modèle.
- Incident de prédiction attribuable à la version déployée.
- Régression fonctionnelle après une mise en production.
- Décision manuelle documentée de l'opérateur.

Une dérive des données seule ne justifie pas automatiquement un rollback. Elle peut nécessiter une analyse ou un réentraînement du modèle.

### Préconditions

- Serveur MLflow disponible.
- API de production accessible.
- Alias production existant.
- Tag previous_production_version renseigné.
- Version précédente disponible dans le registre.
- ADMIN_TOKEN configuré.
- Aucun autre déploiement ni rejeu en cours.

### Vérification préalable

```bash
python -m scripts.rollback \
    --expected-current 4 \
    --reason "Vérification préalable" \
    --dry-run
```

La version 4 est un exemple et doit être remplacée par la version actuellement concernée par l'incident.

### Exécution

```bash
python -m scripts.rollback \
    --expected-current 4 \
    --reason "Dégradation confirmée des performances"
```

### Vérifications après rollback

- Endpoint /health disponible.
- Version servie égale à la version restaurée.
- Alias production cohérent avec le service.
- Prédictions fonctionnelles.
- Alias staging inchangé.
- Historique SQLite conservé.
- Opération enregistrée dans reports/release_log.md.

### Validation opérationnelle du rollback

Le mécanisme de rollback a été validé sur l'environnement local de Brahim contenant le modèle réel.

Le scénario exécuté comprend :

1. Vérification préalable en mode dry-run.
2. Confirmation de la version 4 en production.
3. Retour arrière de la version 4 vers la version 1.
4. Vérification de la cohérence entre MLflow et l'API.
5. Exécution réussie des tests de fumée sur la version 1.
6. Redéploiement contrôlé de la version 4.
7. Vérification finale de la disponibilité du service.

L'alias staging est resté sur la version 4 pendant le rollback.

Les preuves sont disponibles dans evidence/hamza/step10/.

Le déclenchement du rollback est manuel. Le retour vers le modèle factice constitue une démonstration académique de la réversibilité et non une stratégie de secours adaptée à un véritable environnement bancaire.

### En cas d'échec

Si le rechargement échoue, le script tente de rétablir la version initialement en production.

Si cette récupération échoue également, l'opération est journalisée avec ROLLBACK_RECOVERY_FAILED.

Une intervention manuelle est alors nécessaire :

1. Suspendre les nouvelles opérations de déploiement.
2. Vérifier les alias dans MLflow.
3. Vérifier la version réellement chargée via /health.
4. Examiner les logs du service.
5. Rétablir une version validée et cohérente avec le registre.

### Limites

Le rollback est déclenché manuellement à ce stade.

Les seuils de performance, le volume minimal de feedbacks et l'automatisation du déclenchement seront définis lors de l'intégration du monitoring et d'Alertmanager.

La restauration du modèle factice est réservée à la démonstration académique de la réversibilité.

## Observabilité — Prometheus

Le service FastAPI expose des métriques opérationnelles et métier via la route `/metrics`.

### Démarrage

```bash
docker compose -f docker/docker-compose.yml up -d \
    mlflow api prometheus
```

Interfaces disponibles :

- API : http://localhost:8000
- Métriques : http://localhost:8000/metrics
- Prometheus : http://localhost:9090
- MLflow : http://localhost:5000

### Métriques opérationnelles

- api_requests_total : volume des requêtes.
- api_request_latency_seconds : latence des requêtes.
- api_errors_total : nombre d'erreurs par type.

### Métriques du modèle

- model_score : distribution des probabilités de défaut.
- model_decisions_total : décisions par version.
- model_info : version actuellement chargée.
- feedback_received_total : feedbacks enregistrés.
- model_feedback_count : observations labellisées.
- model_recall_feedback : rappel sur le lot de monitoring.
- model_brier_feedback : score de Brier.
- model_feedback_metrics_available : disponibilité des
  métriques de performance.

Les performances sont calculées par version du modèle à partir de la jointure SQLite entre predictions et feedback.

La lecture est effectuée dans le conteneur en lecture seule.

### Isolation du monitoring

La variable MONITORING_FEEDBACK_ENABLED permet d'activer le calcul des performances sur une instance dédiée au lot feedback_monitor.

Elle est désactivée par défaut pour éviter de mélanger les observations de réentraînement et de monitoring.

### Limites

Les compteurs HTTP sont conservés en mémoire et sont réinitialisés lors du redémarrage de l'API.

Les métriques de performance sont recalculées depuis SQLite.

Le service utilise un seul worker Uvicorn.

Le calcul du PSI et les tableaux de bord Grafana sont désormais intégrés.

Les alertes automatiques et le webhook de décision seront intégrés dans l'étape suivante.

Les preuves sont disponibles dans evidence/hamza/step11/.

## Détection de dérive des données (PSI)

Le service calcule le Population Stability Index pour chacune des 21 features du modèle.

La référence est chargée depuis l'artefact reference_distribution.json de la version active dans MLflow.

### Métriques exposées

- model_feature_drift : PSI par feature.
- model_drift_sample_count : taille de la fenêtre.
- model_drift_reference_available : disponibilité de la référence.
- model_drift_metrics_available : disponibilité du calcul.
- model_drift_reference_fixture : utilisation d'une référence de test.

Le calcul utilise les 500 dernières prédictions avec un minimum de 100 observations.

### Scénario nominal

```bash
python -m scripts.simulate_drift \
    --scenario data-stable \
    --input tests/fixtures/sample_credit.csv \
    --url http://localhost:8002
```

### Scénario de dérive des données

```bash
python -m scripts.simulate_drift \
    --scenario data \
    --input tests/fixtures/sample_credit.csv \
    --url http://localhost:8002
```

Les scénarios sont exécutés sur des bases SQLite isolées.

La simulation modifie volontairement LIMIT_BAL, AGE et PAY_1.

Le PSI est ensuite mesuré via Prometheus.

Le scénario data-stable ne modifie aucune feature.

Les labels historiques ne sont pas renvoyés à l'API dans ces deux scénarios.

### Limites

Les valeurs de PSI obtenues avec la fixture constituent une validation technique et non une mesure réelle de dérive d'une population bancaire.

La référence de test est réservée à l'instance de simulation.

Une dérive des données seule ne déclenche pas de rollback.

Les preuves sont conservées dans evidence/hamza/step12/.

## Tableaux de bord Grafana

Grafana permet de centraliser la surveillance du service de prédiction, du modèle et de la dérive des données.

### Démarrage

```bash
make monitoring-up
```

Interfaces disponibles :

| Service | URL |
|---|---|
| API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Provisioning automatique

La source de données Prometheus et le tableau de bord
Grafana sont provisionnés automatiquement au démarrage.

Les fichiers de configuration sont versionnés dans
monitoring/grafana/.

Le tableau de bord est accessible dans le dossier
Credit Default MLOps.

### Indicateurs surveillés

- Disponibilité du service et version active du modèle.
- Débit HTTP, latence p95 et erreurs serveur.
- Distribution des probabilités de défaut.
- Répartition des décisions métier.
- Nombre de feedbacks disponibles.
- Rappel et score de Brier calculés sur les feedbacks.
- PSI par feature et taille de la fenêtre glissante.
- Disponibilité et provenance de la référence PSI.

### Séparation des environnements

Le sélecteur Environnement permet de distinguer :

- credit-default-api : instance de production.
- credit-default-simulation : instance de simulation.

Les scénarios de monitoring utilisent des bases SQLite
distinctes de la base de production.

### Limites

L'absence de feedback ou de référence est représentée comme une métrique indisponible, et non comme une performance parfaite ou une absence de dérive.

La référence issue des fixtures est réservée aux démonstrations techniques.

Les seuils affichés dans Grafana constituent des indicateurs de diagnostic. Ils ne déclenchent pas encore d'action automatique.

Les preuves sont disponibles dans evidence/hamza/step13/.

### Observabilité et monitoring

Le dispositif de monitoring repose sur quatre composants :

- **Prometheus** : collecte des métriques et évaluation
  des règles d'alerte.
- **Grafana** : visualisation des performances du service,
  des dérives et des performances du modèle.
- **Alertmanager** : transmission et regroupement
  des notifications.
- **Decision Webhook** : authentification des alertes,
  journalisation des décisions et contrôle du rollback.

#### Accès aux services

| Service | Adresse |
|---|---|
| API FastAPI | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Decision Webhook | http://localhost:8003/health |

#### Alertes opérationnelles

| Alerte | Condition principale | Décision |
|---|---|---|
| ServiceUnavailable | Service indisponible | Investigation du service |
| HighDataDrift | PSI >= 0,25 | Investigation des données |
| ModelPerformanceDegraded | Rappel < 0,56 ou Brier > 0,20 | Investigation des performances |

Les règles tiennent également compte de la disponibilité des métriques et de la taille minimale des échantillons.

Le rollback automatique est désactivé par défaut et soumis à des conditions supplémentaires de sécurité.

Pour les seuils détaillés, les procédures d'intervention et les scénarios de validation, consulter le [runbook d'exploitation](docs/runbook.md).

#### Démarrage du monitoring

Le démarrage nécessite la configuration locale du secret d'authentification du webhook conformément aux instructions d'installation.

Le secret ne doit jamais être versionné.

```bash
make monitoring-up
```

#### Sécurité du rollback automatique

Le rollback automatique est désactivé par défaut.

Son activation nécessite un feedback de production explicitement autorisé, des indicateurs de dégradation confirmés et une version précédente validée.

Les notifications provenant de scénarios simulés ne peuvent pas modifier la production.

Les preuves de validation sont disponibles dans
`evidence/hamza/step14/`.