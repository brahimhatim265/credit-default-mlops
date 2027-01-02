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

## Installation et démarrage complet

**Prérequis :** Git, Linux ou WSL2 (Ubuntu recommandé), Python 3.11 avec le module `venv`, GNU Make, `curl`, `sha256sum`, Docker et Docker Compose v2. Docker doit être démarré et accessible depuis le terminal. Une connexion réseau est nécessaire lors de la première installation (PyPI et images Docker). Préférer un dossier du système de fichiers Linux de WSL pour le clone et l'environnement Python. Les ports 5000, 8000, 8001 (staging temporaire), 8003, 9090, 9093 et 3000 doivent être libres.

Depuis un terminal Linux/WSL :

```bash
git clone https://github.com/brahimhatim265/credit-default-mlops.git
cd credit-default-mlops
make start
```

La commande unique `make start` :

1. initialise les répertoires et secrets locaux (`make init-env`), sans écraser une configuration existante ;
2. crée ou réutilise `.venv` et installe les dépendances verrouillées si nécessaire ;
3. vérifie l'empreinte SHA256 du jeu de données brut et démarre MLflow ;
4. sur un registre neuf, crée le modèle factice, exécute le pipeline DVC complet, vérifie la quality gate et enregistre un candidat validé sous `staging` ;
5. teste le candidat dans une instance temporaire isolée, puis effectue sa release contrôlée vers `production` ;
6. démarre les six services (MLflow, API, Prometheus, Grafana, Alertmanager, webhook) et vérifie leur disponibilité et la cohérence de la version servie.

Si un modèle réel validé est déjà en production, il est réutilisé : aucun réentraînement ni enregistrement supplémentaire n'est nécessaire, même si l'alias `staging` a été retiré. Si l'initialisation est interrompue avec un modèle factice en production, un candidat existant n'est repris que si sa provenance et son verdict sont cohérents ; sinon le démarrage échoue explicitement. Une quality gate rejetée ne doit jamais être contournée.

```bash
make status
curl -fsS http://localhost:8000/health
source .venv/bin/activate
```

Le numéro de version MLflow est **local au registre** : les exemples historiques de Brahim (v4, v5) et de Hamza (v2) ne sont pas des constantes de configuration. Vérifier la version réelle via `/health` avant toute opération.

Pour reprendre après un arrêt normal, relancer Docker puis `make start`. Pour arrêter sans supprimer les volumes : `make down`. Ne pas utiliser `docker compose down -v` ni supprimer les volumes pour résoudre un incident de démarrage. La configuration locale et les données persistantes doivent rester sauvegardées. Les commandes manuelles de pipeline, de release et de monitoring restent disponibles ci-dessous.

### Configuration locale et secrets

`make init-env` (également appelé au démarrage) crée notamment `.env` et `monitoring/data/webhook-token.txt` s'ils sont absents. Le fichier du jeton doit exister **avant** le montage Docker ; sinon Docker peut créer un répertoire à cet emplacement. Si le chemin existe sous forme de répertoire, arrêter le démarrage et le corriger selon le [runbook](docs/runbook.md). Ne jamais committer les jetons, la base SQLite, les exports locaux ni les fichiers d'environnement. Les identifiants d'administration sont réservés à cet environnement académique.

Pour les démonstrations de la barrière de qualité : `make demo-nominal`, `make demo-fail-gate`, `make demo-fail-data` (sur un environnement de démonstration). Contrôles : `make lint test-data test-model test-api`.

### Validation depuis un clone neuf (Hamza, étape 15)

Le démarrage complet est testé dans un nouveau clone, avec un nom de projet Compose distinct et des volumes indépendants. L'environnement habituel est arrêté temporairement pour libérer les ports, puis restauré sans suppression de ses volumes. La validation couvre le premier démarrage, le contrôle du modèle réellement servi, les artefacts du registre, la réutilisation au second démarrage et le cas sans alias `staging`. Le dossier de preuves est `evidence/hamza/step15/fresh-install/` ; voir la [matrice des preuves](evidence/matrix.md) pour les contrôles et leurs traces.

En cas de première installation interrompue par un problème réseau, conserver le log, vérifier l'accès à PyPI, puis relancer `make start` dans le même clone. Ne pas modifier les versions verrouillées sans diagnostic et validation.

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

**À savoir.** Le feedback et les dérives sont **simulés** ; le retour arrière réel démontré est manuel. Le contrôleur de rollback automatique est implémenté et testé avec des dépendances simulées, mais désactivé par défaut. Aucun usage bancaire réel n’est visé. Détails : section 11 du rapport.
<!-- presentation:end -->

## Données

- Jeu de données : UCI « Default of Credit Card Clients » (Yeh, 30 000 clients, Taïwan, 2005), licence CC BY 4.0. Source : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (téléchargé le 2026-12-02).
- Fichier brut `data/raw/default of credit card clients.xls`, versionné dans Git et **non modifié**. SHA256 : `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (vérifiable avec `cd data/raw && sha256sum -c SHA256SUMS`).
- Citation : Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the predictive accuracy of probabilistic estimates of default of credit card clients.* Expert Systems with Applications, 36(2), 2473-2480.
- Détails des colonnes et pièges connus : `docs/data_dictionary.md`. Préparation : `make pipeline`.

## Données et pipeline

Section de Brahim (données, pipeline, modèle, registre). Les commandes se lancent depuis la racine du dépôt.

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

**Audit d'équité et model card (étape 7, innovation de Brahim).** `make audit` (ou `make pipeline`) produit `reports/fairness_table.csv` et `reports/fairness_report.md` : pour les groupes `SEX` et les tranches d'`AGE`, effectifs, taux d'acceptation automatique, d'examen et de refus, taux de faux refus et rappel, avec intervalles de Wilson à 95 %, écarts entre groupes et limites écrites. L'audit est **descriptif** : il ne conclut ni à l'équité ni à la discrimination et ne modifie ni modèle, ni seuils, ni gate. `SEX` et `MARRIAGE` ne servent qu'à lui (jamais dans le modèle, l'API ou la base). `make model-card` (ou `make pipeline`) génère `reports/model_card.md` à partir des fichiers du dépôt, sans chiffre saisi à la main. Si la gate rejette le candidat, les deux étapes écrivent des fichiers explicites « non produit » (même nom, aucun faux résultat).

**Graines.** Toutes les graines valent 42 : découpage des données, validation croisée, modèles (`random_state`) et bootstrap de la comparaison des modèles. Deux exécutions complètes avec les mêmes données donnent les mêmes métriques (`reports/train_metrics.json` et `reports/gate_metrics.json`).

**Où sont les rapports (`reports/`).** `model_comparison.md` (choix du modèle), `threshold_report.md` (coûts, seuils, zones), `calibration_report.md`, `gate_report.md` (verdict de la gate), `fairness_report.md` et `fairness_table.csv` (audit d'équité), `model_card.md` (model card), `acceptance_log.md` (journal des promotions). Le format du fichier de référence de la dérive, à l'usage du service de Hamza, est dans `docs/reference_distribution_format.md`.

**Promouvoir un candidat.** `make promote` prend le dernier candidat entraîné. Si la gate l'a déjà évalué (étape DVC `gate`), son verdict est réutilisé après vérification ; un candidat rejeté ou un verdict incohérent est refusé. **La model card est obligatoire** : `promote.py` vérifie que `reports/model_card.md` correspond au run (même empreinte du test, même type de modèle, mêmes métriques de test) et refuse sinon (« lance `make audit` et `make model-card` »). Un candidat accepté est enregistré dans le registre (`credit_default_model`) avec l'alias `staging`. L'alias `production` n'est jamais modifié par ce script.

**Registre.** Le registre MLflow est celui du serveur local (`http://localhost:5000`). Chaque version enregistrée à partir de l'étape 6 contient `reference_distribution.json`, et à partir de l'étape 7 aussi `model_card.md`, dans le dossier de son modèle (voir `docs/reference_distribution_format.md` pour le téléchargement par alias).

**Les trois démos** (décrites à l'étape 5, voir `scripts/demo.py`) : `make demo-nominal` (un candidat valide passe la gate, l'audit et la carte, puis atteint `staging`), `make demo-fail-data` (un fichier invalide arrête le pipeline avant tout entraînement), `make demo-fail-gate` (un candidat volontairement mauvais est rejeté par la gate).

**Limites connues.**
- Le feedback est simulé (rejeu du lot de 15 %), il ne vient pas de vrais clients.
- Le registre MLflow est local à chaque machine : un autre clone ne voit pas les versions enregistrées ici.
- Les valeurs initiales de la gate ont été définies pour la régression logistique ; elles ont été recalculées selon la règle préétablie avant l’évaluation des candidats réentraînés. Les valeurs courantes sont dans `configs/gate.yaml` : PR-AUC ≥ 0,38, rappel ≥ 0,68, précision ≥ 0,38, tolérance absolue de 0,015 sur la PR-AUC de production.
- La gate n'évalue jamais deux fois le même candidat : après un changement de `gate.py` ou de `configs/gate.yaml`, il faut `make pipeline-force`.
- Tant que la version en `production` est le modèle factice, la condition 1 de la gate (comparaison avec la production) est sautée.
- Dans le registre historique de Brahim, les versions 1 et 2 n’avaient pas le fichier de référence et les versions 1 à 3 n’avaient pas la model card. Dans un registre neuf, la première version réelle peut être v2 et contenir les deux artefacts. En cas d’absence de référence, le PSI est indisponible.
- L'audit d'équité est léger : deux variables de groupe, un seul jeu de test, pas d'analyse croisée ; ses limites sont écrites dans `reports/fairness_report.md`.


## Déploiement Docker de l'API (Hamza)

### Prérequis

- WSL2 / Ubuntu
- Docker Desktop avec intégration WSL2
- Docker Compose
- Configuration locale générée avec `make init-env` (automatique via `make start`).

### Démarrage

Utiliser `make start` pour un premier démarrage. Si un modèle est déjà enregistré et que l’on souhaite seulement lancer MLflow et l’API :

```bash
make init-env
make mlflow-up
make up
```

`make up` seul ne réalise ni entraînement ni promotion.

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
- Le candidat n’est ni factice ni marqué `rolled_back=true`.
- L’alias production et la version réellement servie sont cohérents.
- Les tests de fumée sont concluants.

### Démarrage des services

Après initialisation locale et enregistrement d’un candidat staging validé :

```bash
make init-env
docker compose -f docker/docker-compose.yml up -d mlflow api
```

### Démarrage de l'instance temporaire staging

```bash
docker compose -f docker/docker-compose.yml run \
    -d --rm --no-deps \
    --name api-staging \
    -p 127.0.0.1:8001:8000 \
    -e MODEL_ALIAS=staging \
    -e LOG_PREDICTIONS=false \
    -e MONITORING_FEEDBACK_ENABLED=false \
    -e DATABASE_PATH=/tmp/staging-release.db \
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
6. Tente de restaurer l’ancienne version en cas d’échec du déploiement ; si la récupération échoue, suspendre les opérations et suivre le runbook.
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

Les preuves sont disponibles dans `evidence/hamza/step7/` et `evidence/step8/`. Le retrait de staging après rollback dans le registre de Brahim et le refus des candidats marqués `rolled_back=true` empêchent une republication accidentelle par le circuit de release ; l’absence de staging est traitée sans modifier production.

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

Ou en une seule invocation explicite :

```bash
make lint test-data test-model test-api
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

Les feedbacks historiques et les dérives sont simulés et ne représentent pas des observations bancaires réelles.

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
    --input data/processed/feedback_monitor.csv \
    --url http://localhost:8002 \
    --limit 500 --random-sample --seed 42
```

### Simulation de concept drift

```bash
python -m scripts.simulate_drift \
    --scenario concept \
    --input data/processed/feedback_monitor.csv \
    --url http://localhost:8002 \
    --limit 500 --random-sample --fraction 1.0 --seed 42
```

La simulation inverse une fraction configurable des labels sans modifier les features. L’inversion intégrale ci-dessus reproduit le test de résistance de l’étape 14 ; une fraction de 0,40 a également été utilisée pour la démonstration de réentraînement dégradé de Brahim. Ce candidat rejeté constitue l’exception expérimentale documentée dans le rapport : le lot de monitoring ne doit pas entraîner un modèle destiné à la production.

En usage nominal, les données dégradées et le lot de monitoring sont exclus du réentraînement.

Avant chaque nouveau scénario, exporter les résultats, archiver le journal de rejeu, arrêter le conteneur temporaire et créer une nouvelle instance avec une base distincte.

```bash
docker stop api-feedback-simulation
```

### Simulation de changement de population

La détection de dérive, les alertes et le webhook sont implémentés. Recréer une instance isolée puis lancer :

```bash
python -m scripts.simulate_drift \
    --scenario population \
    --input data/processed/feedback_monitor.csv \
    --url http://localhost:8002 \
    --limit 500 --population-share 0.60 --seed 42
```

### Boucle de réentraînement

Pour la boucle de réentraînement, archiver dans `data/feedback/<scénario>/` le CSV exporté sous le nom `feedback.csv` et un seul journal `replay_log_*.csv` correspondant au rejeu. Pour un scénario nominal de promotion :

```bash
make feedback-csv SCENARIO=promotion
make retrain-set SCENARIO=promotion
make retrain-cv SCENARIO=promotion
make retrain SCENARIO=promotion
make promote SCENARIO=promotion
```

La dernière commande n'est autorisée que si la gate accepte le candidat et que la model card est cohérente. Effectuer ensuite la mise en production contrôlée décrite plus haut. Les preuves historiques de la boucle sont dans `evidence/step9/`.

## Observabilité et monitoring

### Démarrage et accès

```bash
make init-env
make monitoring-up
make status
```

`make start` lance déjà tous ces services. `make init-env` assure la présence du fichier local `monitoring/data/webhook-token.txt` avant son montage. Le monitoring de performance sur feedback est désactivé par défaut en production ; utiliser `MONITORING_FEEDBACK_ENABLED=true` dans l'instance de simulation isolée.

| Service | Adresse |
|---|---|
| FastAPI / Swagger | http://localhost:8000/docs |
| État de santé / métriques | http://localhost:8000/health · http://localhost:8000/metrics |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| Alertmanager | http://localhost:9093 |
| Webhook | http://localhost:8003/health |

La source Prometheus et le dashboard « Credit Default MLOps — Monitoring » sont provisionnés automatiquement depuis `monitoring/grafana/`. Sélectionner le job `credit-default-api` ou `credit-default-simulation` avant toute interprétation.

### Métriques et dérive

- Service : `api_requests_total`, `api_request_latency_seconds`, `api_errors_total`.
- Modèle : `model_score`, `model_decisions_total`, `model_info`.
- Feedback : `feedback_received_total`, `model_feedback_count`, `model_recall_feedback`, `model_brier_feedback`, `model_feedback_metrics_available`.
- Dérive : `model_feature_drift` (PSI par variable), `model_drift_sample_count`, `model_drift_reference_available`, `model_drift_metrics_available`, `model_drift_reference_fixture`.

Le PSI compare les valeurs brutes journalisées à la distribution d'entraînement attachée au modèle actif. Fenêtre : 500 prédictions au maximum, minimum 100. Les bornes sont interprétées avec `np.searchsorted(..., side="left")`. Les catégories légales sont conservées, y compris celles dont la proportion de référence est nulle ; l'epsilon est appliqué par le service, sans réécrire l'artefact. En cas de référence ou de données insuffisantes, le PSI reste indisponible, et non égal à zéro. Les performances sont calculées par version à partir des feedbacks joints aux prédictions. Les compteurs HTTP en mémoire repartent de zéro au redémarrage ; les données SQLite restent persistantes.

Pour les démonstrations techniques PSI sans feedback (étape 12), créer une instance de simulation neuve pour chaque scénario, puis utiliser `--scenario data-stable` ou `--scenario data` avec `tests/fixtures/sample_credit.csv` et `--url http://localhost:8002`. La référence de fixture n'est autorisée que pour les tests techniques.

### Alertes et décisions

| Alerte | Condition principale | Décision |
|---|---|---|
| `ServiceUnavailable` | production injoignable 30 s | Investigation du service |
| `HighDataDrift` | PSI ≥ 0,25, au moins 100 prédictions, référence disponible ; 1 min | Investigation des données |
| `ModelPerformanceDegraded` | rappel < 0,56 **ou** Brier > 0,20, au moins 200 feedbacks, version active ; 1 min | Investigation des performances |

Les alertes sont envoyées par Alertmanager au webhook authentifié. Les décisions sont journalisées et dédupliquées. Le seuil de rappel de la gate (0,68) vise l'acceptation d'un candidat ; le seuil de rappel de monitoring (0,56) vise une dégradation critique. Entre ces seuils, une vigilance est nécessaire sans déclenchement au seul critère du rappel. Le seuil d'autorisation du rollback automatique est plus strict : rappel < 0,56 **et** Brier > 0,20, volume et représentation des classes suffisants, métriques fraîches recoupées, origine de production, version précédente validée non factice, absence de tentative antérieure. Le rollback automatique et la confiance dans les feedbacks de production sont désactivés par défaut.

Les résultats de l'étape 14 (500 retours simulés par scénario, modèle réel v2 du registre local de Hamza) sont conservés dans `evidence/hamza/step14/scenarios/`. Le scénario de concept drift déclenche une alerte de performance ; le webhook refuse le rollback simulé (`ROLLBACK_REFUSED_SIMULATION`), et la production reste inchangée. Le retour arrière manuel réel de v5 vers v4 a été démontré séparément par Brahim.

## Exploitation, preuves et limites

- [Runbook d'exploitation](docs/runbook.md) : procédures de diagnostic, rollback manuel, seuils, traitement des alertes, reprise après incident, isolement de la simulation. Le runbook est la référence opérationnelle, sans duplication dans ce README.
- [Contrat API](docs/contract_api.md) : entrées, sorties, seuils, feedback et métriques.
- [Contrat du modèle](docs/contract_model.md) et [format de référence PSI](docs/reference_distribution_format.md).
- [Journal de décisions](decisions/decisions.md), [rapport final](docs/rapport.md), [matrice des preuves](evidence/matrix.md).

Le projet n'est pas un service bancaire de production : les coûts, feedbacks et dérives sont simulés, les alertes sont des seuils expérimentaux, la CI ne déploie pas, les registres sont locaux et le succès d'un rollback automatique réel n'a pas été démontré. Ne jamais activer le rollback automatique sur des feedbacks simulés. Les opérations manuelles et automatiques ne doivent pas être concurrentes.
