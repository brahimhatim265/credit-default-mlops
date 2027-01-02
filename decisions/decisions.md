# Journal des décisions — Credit Default Model (v5)

> Fichier : `decisions/decisions.md`
> Version 5 : **alignée sur les contrats de B (`contract_api.md` v1.2 et `contract_model.md` v1.2), qui font foi.** Par rapport à la v4 : **#40** réécrit (A : `promote.py` jusqu'à `staging` ; B : `release.py` pour le passage en `production`, et `rollback.py`) ; nouvelles décisions **41** (compatibilité entraînement/service), **42** (test WAL en J1 et règle de lecture du feedback) et **43** (deux lots de feedback disjoints) ; précisions apportées à #11, #17, #18, #19, #22, #23, #25, #26, #27, #37. Toutes les décisions sont confirmées par B (date de confirmation 2026-12-01, à corriger si besoin). Les en-têtes des contrats disent encore « proposition à valider » et `contract_model.md` §1 dit encore « à fixer en J1 » pour #36 : ce sont des résidus de rédaction, les deux contrats sont confirmés et #36 est décidé.
>
> **Règle** : toute décision importante est datée, justifiée en une phrase et reliée à une preuve versionnée (fichier, rapport, commande, capture). Toute modification passe par une PR relue par l'autre membre.
>
> **Statuts** : `Décidé` (confirmé par les deux) · `À fixer (J2)` (valeur à calculer après le modèle de référence) · `À faire` (action à réaliser, ne dépend pas de la confirmation de B).
> **Responsables** : A = données, expérimentation, qualité, registre · B = service, déploiement, observabilité, rollback · A+B = ensemble.

---

## 1. Cadrage

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 1 | Décision prédictive | Accepter, examiner manuellement ou refuser une demande de crédit | A+B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 2 | Utilisateur bénéficiaire | Analyste crédit d'une banque | A+B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 3 | Dataset | UCI « Default of Credit Card Clients » (30 000 lignes, CC BY 4.0). SHA256 du fichier brut (calculée avec `sha256sum`, en plus des empreintes MD5 de DVC) notée dans le rapport. | A | Décidé | 2026-12-01 |  |
| 4 | Cible | `default payment next month`, renommée `default` (1 = défaut). Colonne `ID` retirée des variables du modèle (conservée dans le fichier d'audit, voir #38). | A | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 5 | Modèle | Régression logistique (référence) puis HistGradientBoosting. Un seul modèle final. Pas de deep learning. **Choix du 2026-12-06 : HistGradientBoosting** (`learning_rate` 0,05, `max_leaf_nodes` 15, `max_iter` 200, graine 42), retenu par la règle écrite avant les résultats (`pipelines/compare_models.py`) : gain de `cv_pr_auc` 0,053668 pour un bruit de 2 σ = 0,008850 ; écart de calibration maximal en zone 0,2-0,7 de 0,0480 (limite 0,05) ; part d'examen 0,2377 (plage 15 à 25 %). Mesures out-of-fold sur le train seulement, le test n'a pas servi au choix. Le modèle final est le paramètre `train.model_type` de `params.yaml`. | A | Décidé | 2026-12-06 | `reports/model_comparison.md` ; choix à relire par B (PR de l'étape 6). Confirmé par B (v4) pour le principe « référence puis HistGradientBoosting » |
| 35 | Validation du sujet | Sans objet : le sujet est choisi librement parmi ceux proposés ; le professeur ne valide pas les sujets individuellement. Aucune preuve à produire. | A+B | Sans objet |  | Ligne conservée pour ne pas décaler la numérotation. |

## 2. Données, variables et split

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 6 | Variables du modèle | **21 features** : `LIMIT_BAL`, `PAY_1`…`PAY_6`, `BILL_AMT1`…`BILL_AMT6`, `PAY_AMT1`…`PAY_AMT6` (19) + `AGE` + `EDUCATION`. | A+B | Décidé | 2026-12-01 | `contract_api.md` §2 et `contract_model.md` §2 |
| 7 | Variables sensibles | **Règle** : les variables explicitement protégées dans les cadres usuels du crédit (`SEX`, `MARRIAGE`) sont exclues du modèle. `AGE` et `EDUCATION` sont conservées comme facteurs de risque, avec limite documentée. Les quatre colonnes restent dans les données pour l'audit d'équité. Limites à écrire dans le rapport : (1) `AGE` et `EDUCATION` peuvent servir de proxys à des groupes protégés ou à la classe sociale ; (2) retirer `SEX` et `MARRIAGE` ne garantit pas l'équité (autres proxys possibles). | A | Décidé | 2026-12-01 | Pas de comparaison à trois modèles (charge jugée trop lourde) ; audit léger sur le modèle final (#28) |
| 8 | Renommage de colonne | `PAY_0` (UCI) renommée `PAY_1` dans le pipeline. Un seul nom, partout (code, API, tests, rapport). | A | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 9 | Valeurs non documentées | `EDUCATION` 0, 5, 6 → 4 (« autre ») : **fait partie du prétraitement du modèle** (car `EDUCATION` est utilisée). `MARRIAGE` 0 → 3 : audit uniquement. Les `PAY_*` à -2 et 0 sont conservés et documentés. | A | Décidé | 2026-12-01 | Test dans `tests/data/` ; Confirmé par B (v4) |
| 10 | Règles de qualité des données | Deux schémas : **brut** (à l'ingestion, tolère `EDUCATION` 0, 5, 6 et `MARRIAGE` 0, voir #9) et **nettoyé** (après prétraitement). Plages vérifiées sur le schéma nettoyé (`AGE` 18–100, `EDUCATION` dans {1,2,3,4}, `PAY_*` de -2 à 8, `LIMIT_BAL` > 0, `PAY_AMT*` ≥ 0). **Les valeurs négatives de `BILL_AMT*` sont légitimes : ne pas les rejeter.** Test de doublons. Pandera ou Great Expectations. | A | Décidé | 2026-12-01 | Rapport qualité, cas nominal accepté + cas d'échec rejeté ; Confirmé par B (v4) |
| 11 | Split et seed | Stratifié, seed 42 : 70 % train / 15 % test / 15 % feedback. **Pas de jeu de validation séparé** : sélection du modèle, hyperparamètres et calibration des seuils par **validation croisée sur le train uniquement**. Le jeu de test n'est utilisé qu'une fois par candidat, pour la gate. **Le jeu de test est fixe pour toutes les versions du modèle** (condition nécessaire pour que « pas de régression » ait un sens). Prétraitement ajusté sur train uniquement (test automatisé). Limite connue à écrire dans le rapport : tous les candidats sont évalués sur le même test. **Le lot de 15 % est lui-même coupé en deux moitiés disjointes** (seed 42) : `feedback_retrain` et `feedback_monitor` (voir #43). | A | Décidé | 2026-12-01 | `tests/data/` (absence de fuite), `dvc.lock` |
| 12 | Suivi des données et pipeline | **DVC** (local, sans stockage distant) : `dvc.yaml` et `dvc.lock` donnent étapes et empreintes (MD5, propres à DVC ; la SHA256 du fichier brut est calculée à part, voir #3). `make pipeline` appelle `dvc repro`. Seeds fixées, `requirements.txt` verrouillé. Repli sur SHA256 uniquement si DVC pose problème. | A | Décidé | 2026-12-01 |  |
| 38 | Fichier d'audit | Fichier `data/audit/audit_columns.csv` produit **avant** le retrait de `ID` : `ID` + `SEX`, `MARRIAGE`, `AGE`, `EDUCATION`. Le split de #11 conserve `ID` (hors variables d'entrée) pour joindre ces colonnes aux lignes du jeu de test lors de l'audit (#28). `SEX` et `MARRIAGE` ne sont jamais transmises à l'API ni stockées dans `predictions`. | A | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 39 | Récupération des données brutes | Le **fichier brut est versionné dans le dépôt** (`data/raw/`) : il est petit (quelques Mo) et sa licence (CC BY 4.0) autorise la redistribution avec attribution. Un clone propre suffit donc pour relancer le projet, sans compte Kaggle ni dépendance à une URL externe qui peut changer. Règles : (1) le fichier est celui de la **source officielle UCI, non modifié** (si UCI fournit un CSV, on prend le CSV, sinon le fichier d'origine ; toute lecture ou conversion se fait dans l'étape `prepare`, jamais en modifiant le brut ; ajouter au `requirements.txt` la bibliothèque de lecture nécessaire) ; (2) sa **SHA256** est dans `data/raw/SHA256SUMS` et l'étape `prepare` **s'arrête si elle ne correspond pas** ; (3) provenance (URL, date de téléchargement, licence, citation) dans `docs/data_dictionary.md` et le README ; (4) le fichier brut est une **dépendance Git de l'étape `prepare`** dans `dvc.yaml` (un fichier ne peut pas être suivi à la fois par Git et par `dvc add`) : DVC en enregistre l'empreinte dans `dvc.lock` et suit toutes les sorties ; (5) le `.gitignore` contient actuellement `data/raw/*.csv` : **retirer cette règle**. Limite à écrire dans le rapport : pour des données volumineuses on utiliserait un stockage distant DVC ; ce choix est proportionné à un fichier de quelques Mo. | A | Décidé | 2026-12-01 | Complète #3 et #12. Confirmé par B (v4) |
| 43 | Deux lots de feedback disjoints | Le lot de 15 % est coupé en **deux moitiés disjointes**, stratifiées, seed 42 : `feedback_retrain` et `feedback_monitor` (~7,5 % chacune ; fichiers `data/processed/feedback_retrain.csv` et `feedback_monitor.csv`, produits par le split de A). `feedback_retrain` est rejoué **une fois** via l'API (`/predict` puis `/feedback`) pour produire le feedback de réentraînement. `feedback_monitor` est rejoué **uniquement après la promotion**, avec les scénarios simulés de #25, et alimente les métriques de feedback et la règle 2 de #26. Un modèle n'est donc jamais évalué par feedback sur des lignes qui ont servi à l'entraîner (résultats gonflés ; piège signalé dans `contract_model.md` §9). Le script de rejeu (`scripts/replay_feedback.py`, B) écrit un **journal de rejeu** `data/feedback/replay_log_<lot>.csv` (colonnes `batch`, `ID`, `request_id`, `timestamp`) qui permet à A de savoir à quel lot appartient chaque ligne du feedback exporté. Le test fixe n'est jamais mélangé à ces lots. | A+B | Décidé | 2026-12-01 | Split : A ; rejeu : B. Confirmé par B (v5) |
| 44 | Doublons de contenu | 35 lignes sur 30 000 sont identiques à une autre ligne sur toutes les colonnes hors `ID` (les `ID` sont tous uniques). **Proposition : les garder** et les documenter (avertissement dans `prepare`, `docs/data_dictionary.md`) : aucune date par ligne ne permet de dire que ce sont des erreurs (deux clients peuvent avoir le même profil). Alternative écartée : dédoublonner. | A | À valider (B) | 2026-12-02 | `reports/data_exploration.md` |

## 3. Métriques, calibration, seuils et quality gate

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 13 | Métriques | **PR-AUC** pour comparer les modèles (indépendante du seuil). **Rappel et précision** sur la classe défaut, au seuil de décision, pour la gate. F1 en résumé. Score de Brier / courbe de calibration pour les probabilités. Accuracy non utilisée comme critère (78 % de non-défauts). | A | Décidé | 2026-12-01 |  |
| 14 | Déséquilibre des classes | Split stratifié. **Pas de `class_weight="balanced"`** (il gonfle les probabilités et rend les seuils ininterprétables). Probabilités vérifiées par courbe de calibration ; recalibration (sigmoïde ou isotonique, sur CV du train) si nécessaire. | A | Décidé | 2026-12-01 | Correction de la v1 (incohérence #12 vs #9) |
| 15 | Matrice de coûts et seuils | Seuils **déduits de la matrice de coûts** (voir section 7), pas fixés à la main. Stockés dans `configs/thresholds.yaml` (source unique, lue par l'API et par la gate). **Valeurs retenues le 2026-12-04 : `accept_below` = 0,18 et `reject_from` = 0,40**, dérivées des coûts de `configs/costs.yaml` (Ca = 100, Cr = 30, Cm = 18) par `python -m pipelines.thresholds --write`. Contrainte métier : l'examen manuel traite au plus 20 à 25 % des demandes ; cette capacité est la contrainte principale et les coûts en sont le reflet implicite (voir section 7). Calibration des seuils sur les prédictions out-of-fold du train, jamais sur le test. | A | Décidé | 2026-12-04 | Jeu B choisi parmi A (100/25/15), B (100/30/18) et C (100/40/20) : part d'examen 16,2 % (marge de 9 points sous 25 %), stable si `accept_below` baisse de 0,01 ou 0,02 (A dépasserait 25 %), dans la plage visée de 15 à 25 %. Coûts = hypothèses. Détail : `reports/threshold_report.md` |
| 16 | Définition du « positif » | Pour rappel et précision : **positif = score ≥ `accept_below`** (client non accepté automatiquement). Défini une fois dans `configs/gate.yaml` et dans le rapport. | A | Décidé | 2026-12-01 |  |
| 17 | Quality gate | Promotion en `production` seulement si **toutes** les conditions sont vraies : (1) PR-AUC ≥ PR-AUC(production) − tolérance (la production de référence **ignore les versions `dummy=true`** : le modèle factice n'a pas de métriques ; s'il n'y a que lui, la condition 1 est sautée) ; (2) rappel ≥ X ; (3) précision ≥ Y ; (4) PR-AUC ≥ plancher absolu (le premier modèle n'a pas de production à laquelle se comparer) ; (5) tests de données et de modèle verts. Valeurs de X, Y, tolérance et planchers dans `configs/gate.yaml`. **Ordre de calcul** : calibration → seuils → X et Y (ils dépendent de la définition du positif). Les valeurs sont fixées à partir du modèle de référence, justifiées dans ce fichier, et **jamais ajustées uniquement pour passer la gate**. **Valeurs retenues le 2026-12-04** (`configs/gate.yaml`) : rappel ≥ 0,56 et précision ≥ 0,39 (positif = score ≥ 0,18), PR-AUC ≥ 0,36 (plancher absolu : à mi-chemin entre le hasard, 0,22, et la référence, 0,50), tolérance de PR-AUC 0,015. Règle écrite avant les chiffres (docstring de `pipelines/thresholds.py`) : référence moins 2 écarts-types de bruit (bruit de la référence + bruit d'une mesure sur 4 500 lignes, bootstrap, graine 42), arrondie vers le bas. En cas d'échec : non-promotion, rapport dans `reports/` indiquant la condition en échec, ligne dans ce journal. | A | Décidé | 2026-12-04 | Valeurs calculées par règle sur les prédictions out-of-fold ; le modèle de référence passe sa propre gate, un score aléatoire échoue. Détail : `reports/threshold_report.md` §6 |

## 4. Registre, serving et production

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 18 | Registre | MLflow Model Registry, modèle `credit_default_model`. **Alias `staging` et `production`** à la place des stages (dépréciés). À expliquer dans le rapport. Version de MLflow verrouillée (version récente gérant les alias). Chaque run enregistre `accept_below` et `reject_from` en **paramètres** et `test_set_sha256` en **tag** (`contract_model.md` §5) : les seuils utilisés pour la gate sont retrouvables, y compris après un rollback. Un rollback remet l'ancien modèle, pas forcément les anciens seuils : si `configs/thresholds.yaml` a changé depuis, la décision de les restaurer ou non est journalisée dans ce fichier. Le tableau de répartition, qui parle encore de « Staging/Production », est mis à jour. | A | Décidé | 2026-12-01 |  |
| 19 | Chargement du modèle | L'API charge `models:/credit_default_model@production` (alias configurable par `MODEL_ALIAS`, `contract_api.md` §1) au démarrage et à la demande via `/admin/reload`, **protégé par un jeton** (variable d'environnement, jamais dans Git ; si le jeton est absent ou vide, `/admin/*` refuse toute requête ; comparaison en temps constant). Modèle = un seul `sklearn Pipeline` (prétraitement + modèle) avec signature MLflow. | B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 20 | Rollback | Rollback = remettre l'alias `production` sur la version précédente, puis appeler `/admin/reload`. Preuve : journal, capture, test. | B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 21 | Identifiant de requête | `request_id` (uuid4) généré côté serveur, clé de jointure entre prédictions et feedback. | B | Décidé | 2026-12-01 |  |
| 22 | Stockage | SQLite, tables `predictions` et `feedback` (schémas en annexe, à reprendre dans le contrat). Volume Docker partagé entre l'API (écriture) et le pipeline de A (lecture seule) ; mode WAL activé ; `foreign_keys` posé à **chaque connexion** ; `busy_timeout` ; un seul worker uvicorn ; `/feedback` vérifie l'existence du `request_id` avant l'insertion (404). Le mode WAL fonctionne mal à travers la frontière Docker/WSL : **test à faire en J1 et règle de repli en #42**. | B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 23 | Feedback simulé | Rejeu du lot de 15 % : pour chaque ligne, appeler `/predict`, récupérer le `request_id` renvoyé, puis appeler `/feedback` avec le vrai label. Les 21 features sont journalisées dans `predictions`. À signaler comme **simulé** dans le rapport. Le rejeu se fait en deux lots disjoints (#43). | B | Décidé | 2026-12-01 |  |
| 24 | Stratégie de mise en production | **Promotion par alias** : candidat → alias `staging` → test de fumée (`/health`, quelques `/predict`) → alias `production` → `/admin/reload`. Un seul mécanisme de mise en production et de retour arrière (voir #20). Procédure exacte : #40. Blue/green (deux conteneurs derrière un proxy) ou canary (répartition aléatoire du trafic dans l'API) seulement en bonus. | B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 36 | Backend MLflow | MLflow tourne comme un **service dans `docker compose`** (nom `mlflow`, port 5000), avec le backend SQLite (`mlflow.db`) et les artefacts stockés dans un volume Docker du serveur, **proxy d'artefacts activé**. Les clients (pipeline de A, API de B) y accèdent **par HTTP** : `http://mlflow:5000` depuis un conteneur, `http://localhost:5000` depuis WSL. Aucun chemin de fichier n'est partagé entre conteneurs (avec un simple `mlflow.db` partagé, les chemins d'artefacts enregistrés sont ceux de la machine qui a écrit et le chargement depuis l'autre conteneur peut échouer). Le service est écrit par A en J1 (A en a besoin en premier) et relu par B. Cible `make mlflow-up` pour le démarrer avant `make pipeline`. L'API charge le modèle par `models:/credit_default_model@production` (#19). | A+B | Décidé | 2026-12-01 | `contract_model.md` §1. Confirmé par B (v4) |
| 37 | CI (GitHub Actions) | Workflow `.github/workflows/ci.yml` (écrit par B), déclenché à chaque PR et à chaque push sur `main`, en **Python 3.11** (même version que l'image Docker et le `.venv`). Quatre contrôles, **tous obligatoires** pour fusionner : (1) **lint** : `make lint` (ruff) ; (2) **tests de données et de modèle** : `make test-data test-model` sur l'échantillon `tests/fixtures/sample_credit.csv` (~500 lignes stratifiées, fourni par A) ; le pipeline complet n'est **pas** relancé en CI ; (3) **tests d'API et de contrat** : `make test-api` avec `tests/fixtures/dummy_model.joblib` (aucun serveur MLflow en CI) ; (4) **build** : construction de l'image Docker de l'API et `docker compose config` pour valider le fichier compose, **sans publication d'image**. Les mêmes cibles Make servent en local et en CI (`make test` = `lint` + les trois lots de tests) : A définit `lint`, `test-data`, `test-model`, B définit `test-api`. Aucun secret requis en CI (jeton d'administration factice). Il n'y a pas de déploiement automatisé : la mise en production se fait par les scripts de promotion (`promote.py`, puis `release.py`, #40), à signaler dans le rapport (section 9). | B | Décidé | 2026-12-01 | Preuve : exécution verte du workflow sur une PR (capture). Confirmé par B (v4) |
| 40 | Promotion en production et rollback | **Responsabilités (`contract_model.md` §7.3)** : **A** : `scripts/promote.py` (gate, enregistrement de la version, alias `staging`). **B** : `scripts/release.py` (test de fumée, tag `previous_production_version`, alias `production`, `POST /admin/reload`) et `scripts/rollback.py`. **Flux** : gate (A) → version enregistrée + alias `staging` → **test de fumée** (B) sur une instance de l'API lancée avec `MODEL_ALIAS=staging` et `LOG_PREDICTIONS=false` (aucune écriture dans `predictions`), qui vérifie `/health` (champ `model_alias`), quelques `/predict` valides et un `/predict` invalide (422) → `release.py` pose `previous_production_version` sur la nouvelle version (= version actuelle de `production`) puis déplace l'alias `production` → `/admin/reload`. **Rollback** : `rollback.py` lit `previous_production_version` sur la version en production, replace l'alias, appelle `/admin/reload`. **Précisions demandées à `release.py`** (elles complètent le contrat sans le contredire) : (1) refuser toute version qui n'a pas l'alias `staging` et le tag `gate_status=passed` ; (2) si `/admin/reload` échoue, remettre l'alias `production` sur l'ancienne version et sortir en erreur (l'API garde de toute façon l'ancien modèle, `contract_api.md` §3.4 : le registre ne doit pas contredire l'API) ; (3) journaliser chaque promotion et chaque rollback dans `reports/release_log.md` (preuve). A tient `reports/acceptance_log.md` pour les décisions de la gate. | A+B | Décidé | 2026-12-01 | `contract_model.md` §7.3, `contract_api.md` §1, §3.1, §3.4. Confirmé par B (v5) |
| 41 | Compatibilité entre entraînement et service | (1) **Un seul fichier de dépendances verrouillées** (`requirements.txt`) pour le `.venv`, l'image Docker de l'API et la CI : Python 3.11, scikit-learn, MLflow, pandas et numpy identiques (`contract_model.md` §1). (2) Tout le prétraitement personnalisé (dont `clean_education`) vit dans **`common/preprocessing.py`**, en **fonctions nommées, jamais de `lambda`** (`contract_model.md` §3) : une fonction d'un module est sérialisée par référence, le module `common/` doit donc exister dans l'image de l'API (paquet installé ou copié dans l'image, ou `code_paths` à l'enregistrement ; vérifier le nom du paramètre dans la version de MLflow). (3) Un test charge le modèle dans un **processus neuf** où seul `common/` est importable (`contract_model.md` §11). (4) La signature MLflow est une **documentation**, non vérifiée par `mlflow.sklearn.load_model` ; sa sortie est de forme (n, 2) avec la colonne 1 = probabilité de défaut ; les types sont garantis par la validation de l'API (`contract_model.md` §2, §4). | A+B | Décidé | 2026-12-01 | Confirmé par B (v5) |
| 42 | Test WAL en J1 et lecture du feedback | **Test à faire en J1 (B, avec A)** : l'API écrit dans `serving.db` (volume prévu) en recevant environ 200 `/predict` puis `/feedback` en continu, pendant qu'A ouvre la base **en lecture seule** depuis WSL (`file:serving.db?mode=ro`) et compte les lignes de la jointure. **Succès** : aucune erreur `database is locked` ni `disk I/O error`, et des comptes cohérents. **Si le test réussit** : A lit la jointure `predictions` + `feedback` en lecture seule et écrit `data/feedback/feedback_YYYYMMDD.csv` (`contract_api.md` §6, `contract_model.md` §9). **Si le test échoue** : A ne lit jamais le fichier ; B fournit `serving/export_feedback.py`, exécuté dans le conteneur de l'API (`make export-feedback`, qui appelle `docker compose exec`) et qui écrit **le même CSV** dans `data/feedback/` (dossier monté). L'autre repli du contrat (le pipeline de A dans un conteneur qui monte le même volume) n'est pas retenu, car le pipeline de A tourne dans WSL. Le résultat du test est noté ici. Dans les deux cas le CSV a les colonnes de `contract_model.md` §9. | B | Décidé | 2026-12-01 | Résultat du test J1 à archiver dans `evidence/`. Confirmé par B (v5) |
| 45 | `positive_definition` stricte | La chaîne de `configs/gate.yaml` est exactement celle du contrat (`contract_model.md` §7.1) : `score >= accept_below`, sans valeur entre parenthèses. `pipelines/gate.py` la compare caractère par caractère (plus d'expression régulière) et `pipelines/thresholds.py --write` écrit la même chaîne. | A | À valider | 2026-12-06 | `tests/model/test_gate.py`, `tests/model/test_thresholds.py` ; à relire par B |
| 46 | Gate dans DVC : `--report-only` | L'étape DVC `gate` appelle `pipelines.gate --report-only` : code de sortie 0 dès que l'évaluation est terminée, quel que soit le verdict. Sans cela, une gate qui sort en 1 serait relancée à chaque `dvc repro`, puis refuserait (« déjà évalué »). Le verdict est dans `reports/gate_metrics.json` (déterministe, suivi par DVC) ; `make pipeline` l'affiche et sort en 1 si le candidat est rejeté. `reports/gate_report.json` et `.md` (date, identifiant de run) ne sont pas suivis par DVC. Sans l'option, les codes 0 / 1 / 2 ne changent pas. La gate n'évalue jamais deux fois le même run : après un changement de `gate.py` ou de `configs/gate.yaml`, `make pipeline-force` entraîne un nouveau candidat. | A | À valider | 2026-12-06 | `dvc.yaml`, `tests/model/test_gate.py`, `tests/model/test_pipeline_definition.py` ; à relire par B |
| 47 | `promote.py` réutilise le verdict de la gate | Si le run porte déjà le tag `gate_status`, `promote.py` ne rappelle pas la gate : il relit l'artefact `gate_report.json` du run et ne le réutilise que s'il est cohérent (même run, même `test_set_sha256`, même statut, aucune condition en échec pour un `passed`, `positive_definition` exacte). Run rejeté ou verdict incohérent : refus, rien n'est enregistré. Un run déjà enregistré dans le registre n'est pas enregistré une seconde fois. L'alias `production` n'est jamais touché. `make promote` sans `RUN_ID` promeut le dernier candidat (`reports/last_train_run.json`). | A | À valider | 2026-12-06 | `tests/model/test_promote.py`, `tests/model/test_gate.py` ; à relire par B |
| 48 | Fichier de référence de la dérive | `reference_distribution.json` (format : `docs/reference_distribution_format.md`) : distribution des 21 variables **brutes** du train (`EDUCATION` non nettoyée). Variables `PAY_*` et `EDUCATION` : une case par valeur légale de l'API ; les 14 autres : déciles dédoublonnés, intervalles ouverts aux extrémités (`borne_{i-1} < x <= borne_i`, `np.searchsorted(..., side="left")`). Proportions brutes, sans epsilon (B l'applique). Produit par l'étape DVC `reference`, journalisé avec chaque candidat **dans le dossier du modèle, à côté de `MLmodel`** (`MlflowClient.log_model_artifact`, testé avec MLflow 3.18) : B le télécharge par `models:/credit_default_model@<alias>/reference_distribution.json`. Les versions 1 et 2, enregistrées avant l'étape 6, n'ont pas ce fichier. | A (lecteur : B) | À valider | 2026-12-06 | `tests/model/test_reference.py`, `tests/model/test_train_integration.py` ; à relire par B |
| 49 | L'audit d'équité lit le jeu de test (liste blanche) | Deuxième lecture de `test.csv`, voulue et décrite par #28, uniquement pour **décrire** le modèle final déjà accepté par la gate : aucune sélection, aucun réglage n'en découle. Liste blanche explicite (test `test_sensitive_columns_and_test_access.py`) : `split.py` le produit, `train.py` n'en hache que les octets, `gate.py` et `fairness_audit.py` le lisent ; `model_card.py` ne le lit jamais (chiffres du test lus dans le JSON de la gate). L'audit s'arrête si ses prédictions ne redonnent pas exactement les métriques de la gate. | Étape 7 |
| 50 | `promote.py` exige la model card | Avant d'enregistrer, `promote.py` vérifie que `reports/model_card.md` correspond au run (même `test_set_sha256`, même type de modèle, mêmes métriques de test, bloc `model-card-check` de la carte) et refuse sinon (code 2, rien d'enregistré, message « lance `make audit` et `make model-card` »). La carte est ajoutée au dossier du modèle journalisé (`MlflowClient.log_model_artifact`, même méthode que #48) juste avant l'enregistrement : elle suit la version. Les versions 1 à 3 ne l'ont pas (dossier immuable). | Étape 7 |
| 51 | Sorties de l'audit et de la carte si la gate rejette | Les étapes DVC `audit` et `model_card` ne plantent pas (code 0) : mêmes noms de fichiers, contenu explicite « candidat rejeté : audit non produit » / « model card non produite », aucun chiffre. `promote.py` refuse de toute façon un run rejeté et une carte sans bloc de cohérence. | Étape 7 |
| 52 | Seuil de « petit effectif » de l'audit | Un taux est marqué **fragile** si son dénominateur compte moins de 100 lignes ou s'il repose sur moins de 30 événements ; un groupe de moins de 100 lignes est « petit groupe ». Intervalles de Wilson à 95 % pour tous les taux, Newcombe pour les écarts. Seuils écrits dans `pipelines/fairness_audit.py` (`SMALL_ROWS`, `SMALL_EVENTS`) et dans le rapport. | Étape 7 |
| 53 | Pas de conclusion d'équité | L'audit est descriptif : ni « équitable » ni « discrimine ». Le rapport entre taux d'acceptation n'est comparé à aucun seuil (ni juridique, ni règle des 80 %). L'audit ne modifie ni modèle, ni seuils, ni coûts, ni gate. Les pistes (entraînement sans `AGE` ni `EDUCATION`, suivi en production) restent non réalisées. | Étape 7 |
| 54 | Intégration du vrai modèle : résultat | **Réussie le 2026-12-09, sur la machine de A** (le registre est local, #41). `/health` : version **1** (factice) → version **4**, alias `production`, `model_loaded = true`. Registre : alias `production` sur la version 4 (qui garde aussi `staging`), tag `previous_production_version = 1` sur la version 4, versions 1 à 3 inchangées. Test de fumée de B : `PASSED (version 4)` ; `release.py` : `RELEASE: SUCCESS — v1 -> v4`. `check_model_contract` : 24 vérifications OK, 0 avertissement, pour `staging` puis `production`. `verify_integration` : 16 vérifications OK avant et après, écart maximal de probabilité API/local **0.000000** sur 28 lignes (tolérance 1e-6), décisions conformes à 0,18 / 0,40, 422 conformes. Bibliothèques identiques entre le modèle enregistré, `requirements.txt` et l'image de l'API : Python 3.11.18, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.4.6, MLflow 3.18.0, skops 0.16.0. Exemple du contrat : 0.279073 (factice, version 1) puis 0.152246 (version 4, décision `accept`). Preuves : `evidence/step8/`. | Étape 8 |
| 55 | Contrat du modèle v1.3 ; le tag `contract_version` reste `1.2` | `docs/contract_model.md` v1.3 documente les écarts constatés après les étapes 2 à 7 (section 13). Le tag écrit par les scripts n'est **pas** changé : la constante est dupliquée dans `pipelines/train.py`, `pipelines/reference.py`, `scripts/promote.py` et `scripts/make_dummy_model.py`, `train.py` et `reference.py` sont des dépendances DVC (les modifier force un nouvel entraînement, hors étape 8) et quatre tests comparent `1.2`. Les versions 1 à 4 gardent `1.2`. À faire au prochain candidat : une constante unique à `1.3`. `docs/contract_api.md` n'est pas modifié (fichier de B). | Étape 8 |
| 56 | Les appels de vérification écrivent dans `predictions` | `scripts/verify_integration.py` appelle `/predict` sur l'instance de production : chaque réponse 200 écrit une ligne dans `predictions` (contrat API §3.2), donc entre dans la fenêtre glissante du PSI et dans `model_decisions_total`. Le rapport indique le nombre de lignes écrites. B vide la base ou ignore ces lignes **avant** le rejeu de l'étape 9. Les requêtes rejetées (422) n'écrivent rien. | Étape 8 |
| 57 | Pas de test de rollback à l'étape 8 | La première release met le vrai modèle à la place du modèle factice : son `previous_production_version` est la version 1 (factice). Revenir dessus ne démontre rien d'utile ; le rollback se teste après une seconde release (étape 9). | Étape 8 |
| 58 | Outils d'intégration en lecture seule | Les trois scripts lisent le registre (ils ne posent aucun alias ni tag), lisent `serving/init_db.sql` **comme un fichier texte** (jamais `serving.db`, #42) et n'appellent pas les scripts de B. Tout échec renvoie un code non nul avec le nom de la vérification et les valeurs. La comparaison API/local utilise une tolérance de 1e-6 (l'API ne tronque pas la probabilité). | Étape 8 |
| 59 | Planchers de la gate rouverts (option b) | Décision du 2026-12-20, prise **avant tout candidat de l'étape 9** et sans connaître leur résultat : `configs/gate.yaml` passe de 0.56 / 0.39 / 0.36 à `min_recall` 0.68, `min_precision` 0.38, `min_pr_auc` 0.38, valeurs de la règle écrite pour le modèle final (HistGradientBoosting), issues de `reports/threshold_report.md` section 6. La tolérance reste 0.015. Marges de la version 4 : 0.016482 sur le rappel, 0.021739 sur la précision. Les seuils 0,18 / 0,40 sont confirmés. Aucune valeur de `configs/` ne sera plus modifiée pendant l'étape 9. | Étape 9 |
| 60 | Le feedback exporté est validé, pas relu en base | A ne lit jamais la base. B exporte avec `make export-feedback` ; `pipelines/validate_feedback_export.py` contrôle le CSV contre le contrat §9 (en-tête exact, types, `default` dans {0,1}, horodatage ISO, `request_id` unique, tri par `(timestamp, request_id)`) et, si on le donne, compare les `request_id` au journal de rejeu. Le champ `timestamp` correspond à l'horodatage du feedback. Les deux exporteurs utilisent désormais la même implémentation en lecture seule. Le contrat CSV de 25 colonnes est conservé. Le feedback est **simulé** (#23, #25). | Étape 9 |
| 61 | Construction du jeu de réentraînement | `pipelines/build_retrain_set.py` = train + lot `feedback_retrain` avec les labels du feedback exporté. Jamais de ligne du test fixe, ni du lot `feedback_monitor`, ni du train en double ; un ID en double ou absent du journal bloque. Scénario nominal : 0 label différent ; scénario dégradé : au moins 1. Le CSV et le manifeste (SHA256, `simulated_feedback: true`, sans date) sont déterministes. Le nom de lot du journal de B pour ce lot est `feedback_train` (option `BATCH_LABELS`) ; `simulate_drift` écrit toujours `feedback_monitor`. | Étape 9 |
| 62 | Un seul essai par scénario | Le candidat nominal passe par la gate une seule fois, sur le même jeu de test que les autres. Un rejet est un résultat, pas un échec à rejouer. `make retrain-cv` donne une estimation hors-échantillon sans MLflow ni jeu de test avant la gate. Le paramètre `--fraction` de la dérive est un paramètre de démonstration ; aucune valeur de `gate.yaml`, `thresholds.yaml` ou `costs.yaml` n'est jamais changée pour faire passer ou rejeter un scénario. | Étape 9 |
| 63 | `reference_distribution` d'un candidat de scénario | Calculée sur le jeu de réentraînement (train + feedback simulé), pas sur le train seul (`docs/reference_distribution_format.md`). | Étape 9 |
| 64 | Sorties de scénario isolées | Tout va dans `reports/retrain/<scénario>/` ; aucune sortie suivie par DVC n'est écrite pendant les scénarios. `train.py` reçoit `--train-file`, `--test-file` (haché seulement) et `--extra-tag`. `promote.py` recopie les tags de scénario (`scenario`, `simulated_feedback`, SHA256 du feedback, du journal et du jeu) et ne pose jamais `production` ni `previous_production_version`. Un candidat rejeté n'est pas enregistré : seule une ligne « rejetée » entre dans `reports/acceptance_log.md`. | Étape 9 |
| 65 | Scénario 3 : alerte, décision journalisée, rollback manuel | Le webhook de B refuse les rollbacks issus d'une simulation. La séquence est : alerte → décision journalisée → `rollback.py` lancé à la main. A vérifie ensuite `show_registry --expect`, `check_model_contract --alias production` et `scripts/feedback_metrics.py` (recalcul du rappel et du Brier par version, comparé aux métriques publiées par B). | Étape 9 |
| 66 | La répétition à blanc n'est pas une preuve | Les chiffres obtenus sur copie de travail (faux journal, registre simulé) servent seulement à valider les outils. Les résultats des scénarios 1 à 3 sont ceux des vrais rejeux de B, à ajouter par l'étudiant. | Étape 9 |
| 67 | Résultat réel du scénario 1 : candidat promu | Le 2026-12-21, rejeu simulé de 2250 lignes (lot `feedback_train`, 0 label différent) sur la production v4. Jeu de réentraînement : 21000 + 2250 = 23250 lignes, SHA256 `792b086d…`. Gate sur le jeu de test fixe : PASSÉE (PR-AUC 0.548925 ≥ 0.528406 = v4 0.543406 − 0.015000 ; rappel 0.688442 ≥ 0.680000, marge étroite de 0.008442 ; précision 0.402704 ≥ 0.380000). Version 5 enregistrée en `staging`, puis release par `release.py` : `production` = v5, `previous_production_version` = 4. Contrat du modèle : 22 contrôles passés ; intégration : 16 contrôles passés. Feedback SIMULÉ. | Étape 9 |
| 68 | Résultat réel du scénario 2 : candidat dégradé rejeté | Le 2026-12-21, rejeu simulé de 2250 lignes avec 900 labels inversés (fraction 0.40, graine 42), production = v5. Estimation hors-échantillon : précision 0.364068, PR-AUC 0.529052. Gate sur le jeu de test fixe : REJETÉE sur la condition 4 (précision 0.354186 < 0.380000) ; PR-AUC 0.543320 ≥ 0.533925 (v5 0.548925 − 0.015000), rappel 0.773869 ≥ 0.680000. Aucune version créée (registre à 5 versions, `production` = v5), ligne « rejetée » dans `reports/acceptance_log.md`. Un seul essai (#62), aucune valeur de `configs/` modifiée. Feedback SIMULÉ. | Étape 9 |
| 69 | Résultat réel du scénario 3 : alerte et rollback manuel | Rejeu simulé de 2250 lignes (concept, fraction 0.40) sur une instance isolée avec `MONITORING_FEEDBACK_ENABLED=true`, production = v5. Métriques publiées : `model_feedback_count` 2250, rappel 0.408738 (< 0.56), Brier 0.329266 (> 0.20). L'alerte `ModelPerformanceDegraded` est passée en Firing. Recalcul par `scripts/feedback_metrics.py` : identique (`CROSS-CHECK: PASSED`). Le webhook refuse tout rollback issu d'une simulation (#65) : décision humaine journalisée, puis `rollback.py` (dry-run, puis réel) le 2026-12-24 : `production` = v4, `staging` reste sur la v5. Contrat du modèle v4 : 22 contrôles passés ; intégration : 16 contrôles passés. Feedback SIMULÉ. | Étape 9 |
| 70 | Nom du lot de réentraînement | C'est **un seul et même lot** : `feedback_retrain` dans les fichiers de données, les contrats et #43, `feedback_train` dans le journal de rejeu de `scripts/replay_feedback.py` et dans le README de B. `build_retrain_set` accepte les deux. Pour tous les nouveaux textes : `feedback_retrain`. Le nom canonique pour les nouveaux rejeux est `feedback_retrain`. L'ancien paramètre `feedback_train` reste accepté pour assurer la rétrocompatibilité, mais il est normalisé dans les nouveaux journaux. Les preuves historiques ne sont pas modifiées. | A+B | À valider (B) | 2026-12-26 |  |
| 71 | État du registre après un rollback | Après le rollback du scénario 3, la version retirée (v5) perd l'alias `staging` et reçoit les tags `rolled_back=true` et `rolled_back_reason`, pour qu'un `release.py` relancé ne la remette pas en production. Opération faite à la main avec `MlflowClient` (`rollback.py` ne la fait pas) ; `production` pointe vers la version restaurée (v4). Limite : `previous_production_version` de v4 vaut 1 (modèle factice). Le script `release.py` refuse explicitement un candidat portant le tag `rolled_back=true`, même si l'alias `staging` lui est réattribué. L'absence de l'alias `staging` entraîne un refus contrôlé d'une demande explicite de release. Elle n'empêche pas le démarrage d'une production déjà validée. Le retrait de `staging` et le marquage de la version rollbackée ont été effectués manuellement lors du scénario de validation du cycle de vie. | A | À valider (B) | 2026-12-27 |  |

## 5. Observabilité, dérive et alertes

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 25 | Dérive simulée | Script `scripts/simulate_drift.py`, **propriétaire : B**. Trois scénarios, tous à signaler comme **simulés** : (a) **dérive des données** : décalage de `LIMIT_BAL` et des `PAY_*`, détectée par PSI ou Evidently ; (b) **changement de population** : rééchantillonnage de lignes réelles en sur-représentant les gros retards `PAY_*` (labels authentiques) ; effets attendus : hausse du taux de refus, de la file d'examen manuel et du taux de défaut observé, **pas de baisse de performance attendue** (la PR-AUC dépend de la prévalence ; effet à mesurer, non garanti) ; (c) **dégradation de performance** : changement de la relation variables → défaut (concept drift), par exemple inversion d'une fraction des labels chez les clients à faible risque ; le rappel baisse et le score de Brier monte. Décaler uniquement les variables ou rééchantillonner ne dégrade pas la performance : limite à écrire dans le rapport. Le scénario (c) alimente la règle 2 de #26. Les scénarios (b) et (c) sont rejoués à partir du lot `feedback_monitor` (#43). | B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 26 | Alertes et décisions (innovation B) | **Alertmanager avec webhook de décision**. Deux règles distinctes : (1) **dérive des données** → alerte + décision de réentraînement ou d'examen (revenir à l'ancien modèle ne corrige pas un changement des données) ; (2) **baisse de performance mesurée par le feedback après une promotion** → rollback par l'alias. Action du webhook **minimale** : écrire la décision dans un journal et appeler le script de rollback pour la règle 2 ; pas de réentraînement lancé depuis Alertmanager (la décision de réentraîner est journalisée, le pipeline est relancé manuellement). La règle 2 ne se déclenche qu'après un **nombre minimal de feedbacks** (valeur dans le runbook) pour éviter les alertes bruitées. La règle 2 est évaluée sur des lignes de `feedback_monitor`, jamais sur des lignes qui ont servi à entraîner le modèle en service (#43). Seuils d'alerte et décisions associées dans le runbook. | B | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 27 | Métriques exposées | Selon le contrat : latence, taux d'erreur, volume, distribution des scores, décisions par modèle, dérive par feature, feedback reçu, version du modèle. Inclut les métriques mesurées par feedback (`model_feedback_count`, `model_recall_feedback`, `model_brier_feedback`), nécessaires à la règle 2 de #26 (voir `contract_api.md` §7). Le PSI est calculé sur une **fenêtre glissante des N dernières requêtes** (N fixé par B dans le runbook, 500 en exemple) et n'est publié qu'au-delà d'un **nombre minimal d'échantillons** (fixé par B dans le runbook) ; en dessous, la métrique n'est pas mise à jour (`contract_api.md` §7). Prometheus + Grafana. | B | Décidé | 2026-12-01 | Confirmé par B (v4) |

## 6. Innovation, démo et collaboration

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 28 | Innovation A | **Audit d'équité** léger sur le modèle final (taux d'acceptation et de faux refus par groupe : `SEX`, tranches d'`AGE` ; `AGE` étant une variable du modèle, l'audit teste un effet direct) + **model card générée automatiquement** dans le pipeline. | A | Décidé | 2026-12-01 |  |
| 29 | Cas d'échec de la démo | A : données invalides **et** gate qui rejette (non-promotion explicite). B : dérive détectée puis rollback. | A+B | Décidé | 2026-12-01 |  |
| 30 | Environnement | Windows avec **WSL2 (Ubuntu)**. Dépôt cloné dans `~` (jamais dans `/mnt/c/`). Docker Desktop avec intégration WSL. `.gitattributes` : `* text=auto eol=lf`. Makefile avec vraies tabulations. README : « testé sous Ubuntu (WSL2) et Linux ». | A+B | Décidé | 2026-12-01 |  |
| 31 | Commande unique | `make pipeline` (A), `docker compose up` (B), `make all` qui enchaîne les deux. | A+B | Décidé | 2026-12-01 |  |
| 32 | Langue | Code et commits en anglais ; **README, documentation et rapport en français**. | A+B | Décidé | 2026-12-01 |  |
| 33 | Workflow Git | Une branche par fonctionnalité, PR relue par l'autre, jamais de commit direct sur `main`. Dépôt public si l'on veut la protection de branche (payante sur dépôt privé, à vérifier) ; sinon règle écrite entre nous. Convention : `feat:`, `fix:`, `docs:`, `test:`, `chore:`. | A+B | Décidé | 2026-12-01 |  |
| 34 | Nom du dépôt | `credit-default-mlops` | A+B | Décidé | 2026-12-01 |  |

---

## 7. Entrée à compléter : seuils issus de la matrice de coûts (#15)

**Notation** : Ca = coût d'un crédit accordé à tort · Cr = coût d'un bon client refusé à tort · Cm = coût d'un examen manuel (supposé fixe, l'examen levant le doute) · p = probabilité de défaut **calibrée**.

| Règle | Formule | Raisonnement |
|---|---|---|
| Refuser (sans examen) | p > Cr / (Ca + Cr) | on refuse quand p × Ca > (1 − p) × Cr |
| Accepter (avec examen) | p < Cm / Ca | on accepte quand p × Ca < Cm |
| Refuser (avec examen) | p > 1 − Cm / Cr | on refuse quand (1 − p) × Cr < Cm |
| Examiner | entre les deux seuils | |

La zone d'examen n'existe que si **Cm < Ca × Cr / (Ca + Cr)**. À vérifier avant de choisir les coûts.

**Exemple (illustratif, non retenu)** : Ca = 5, Cr = 1 → seuil sans examen ≈ 0,17 et condition Cm < 0,83. Avec Cm = 0,2 : accepter sous 0,04, refuser au-dessus de 0,80, examiner entre les deux. Ces seuils enverraient la majorité des demandes en examen, ce qui viole la contrainte « examen ≤ 20–25 % des demandes » : **les coûts doivent être ajustés (Cm plus élevé, ou Ca/Cr différents) jusqu'à respecter cette contrainte**, et la justification écrite ici. La capacité d'examen étant la contrainte principale, les coûts retenus en sont le reflet implicite ; le rapport le dit explicitement.

**À remplir**

| Hypothèse | Valeur retenue | Justification | Date |
|---|---|---|---|
| Ca | 100 | Unité de référence : perte d'un crédit accordé à tort (seuls les rapports comptent) | 2026-12-04 |
| Cr | 30 | Marge perdue sur un bon client refusé : environ 30 % de Ca, un défaut coûte donc environ 3,3 fois plus | 2026-12-04 |
| Cm | 18 | Temps d'analyste : 18 % de Ca ; condition Cm < 23,08 respectée | 2026-12-04 |
| Seuil `accept_below` | 0,18 | Cm / Ca | 2026-12-04 |
| Seuil `reject_from` | 0,40 | 1 − Cm / Cr | 2026-12-04 |
| Part d'examen manuel observée (CV train) | 16,2 % (accepté 68,9 %, refusé 14,9 %) | Sous la capacité de 25 % ; ±0,01 sur un seuil garde la part sous 25 % (pire cas de la grille ±0,02 : 20,7 %) | 2026-12-04 |
| Calibration vérifiée (Brier / courbe) | Brier 0,1402 ; écarts dans l'IC 95 % autour des deux seuils | Autour de `reject_from` les intervalles sont minces (54 à 147 clients) : calibration moins établie, voir `reports/threshold_report.md` §5 | 2026-12-04 |

**Limite connue (2026-12-04).** Les seuils (0,18 / 0,40) et les valeurs de la gate sont calculés avec le modèle de **référence** (régression logistique recalibrée par isotonique). Si le modèle final est HistGradientBoosting (étape 6), la **part d'examen et la calibration autour des seuils doivent être revérifiées** avec `make thresholds MODEL_TYPE=hist_gradient_boosting`, et la décision journalisée ici. Le rapport `reports/threshold_report.md` le dit aussi. Autre limite : autour de `reject_from` = 0,40 les intervalles de calibration comptent seulement 54 à 147 clients ; la calibration y est moins établie qu'autour de `accept_below`. **Levée le 2026-12-06 (étape 6).** Le modèle final est HistGradientBoosting (#5). Vérifié avec `python -m pipelines.thresholds --model-type hist_gradient_boosting` : part d'examen **23,8 %** (acceptés 61,0 %, refusés 15,2 %), sous la limite de 25 % ; autour des deux seuils, aucun intervalle de moins de 100 clients (152 à 256 clients autour de `reject_from`) et aucun écart au-delà de l'intervalle de confiance à 95 % ; coût moyen par demande **12,24** contre 13,52 pour la régression logistique, sous les hypothèses de coûts. Rapport : `evidence/step6/threshold_report_hist_gradient_boosting.md`. **Les valeurs de la gate n'ont pas été modifiées** (rappel 0,56, précision 0,39, PR-AUC 0,36) : appliquée à HistGradientBoosting, la règle de l'étape 4 donnerait 0,68 / 0,38 / 0,38, donc le plancher de précision actuel est un point plus strict pour ce modèle ; les rouvrir demanderait une décision explicite, relue par B, hors de l'étape 6.

Les coûts sont des **hypothèses** : le rapport doit le dire, et indiquer que les seuils en découlent (`configs/thresholds.yaml`). Ces formules ne sont valables que si les probabilités sont calibrées (#14).

## 8. Annexe : schémas SQLite (à reprendre dans le contrat)

**Table `predictions`** : `request_id` (PK, uuid4) · `timestamp` · 21 colonnes de features (noms exacts du contrat) · `default_probability` · `decision` · `model_version`

**Table `feedback`** : `request_id` (PK, FK vers `predictions`) · `true_label` (0/1) · `timestamp`

Mode WAL activé ; volume Docker partagé entre l'API et le pipeline.

## 9. Fonctionnalités simulées ou limitées (à reprendre dans le rapport)

| Élément | Nature | Limite à déclarer |
|---|---|---|
| Dérive des données (#25a) | Simulée par script | Pas observée en production |
| Changement de population (#25b) | Simulé par rééchantillonnage | Labels réels, mais distribution fabriquée ; ne dégrade pas le modèle |
| Dégradation de performance (#25c) | Simulée par inversion partielle de labels | Concept drift artificiel, jamais observé en réel |
| Réentraînement (#26) | Décision journalisée, pipeline relancé à la main | Pas de réentraînement automatique |
| Feedback (#23) | Rejeu d'un lot mis de côté | Pas de vérité terrain réelle différée |
| Coûts (#15) | Hypothèses | Non issus d'une banque réelle |
| Absence de date par ligne | Contrainte du dataset | Pas de split temporel possible |
| Test fixe (#11) | Choix méthodologique | Tous les candidats évalués sur le même jeu |
| Équité (#7, #28) | Audit léger | Proxys possibles, pas de garantie d'équité |
| Mise en production (#37, #40) | Promotion par scripts locaux (`promote.py`, `release.py`) ; CI sans déploiement | Pas de déploiement continu automatisé vers un serveur |

## 10. Points ouverts

- [x] **#15 et #17** : calibration, coûts, seuils, puis X, Y, tolérance et planchers calculés et décidés le 2026-12-04 (étape 4, `reports/threshold_report.md`).
- [x] **Valeurs à fixer par B dans le runbook** : fenêtre N du PSI (500 en exemple), nombre minimal d'échantillons du PSI, nombre minimal de feedbacks de la règle 2 de #26. Fait : `docs/runbook.md` (fenêtre glissante de 500, au moins 100 échantillons pour le PSI, au moins 200 retours dont 30 positifs et 30 négatifs).
- [x] **J1 (B avec A)** : test WAL décrit en #42, résultat archivé dans `evidence/` ; si échec, `serving/export_feedback.py` et `make export-feedback`. Fait : test réussi, 200 prédictions, 200 feedbacks, 200 enregistrements joints (`evidence/hamza/step6/wal_test.txt`).
- [ ] **B** : mettre à jour les en-têtes des contrats (« proposition à valider » → « confirmé ») et la mention « à fixer en J1 » de `contract_model.md` §1 (#36 est décidé).
- [ ] Mettre à jour le tableau de répartition (alias à la place de Staging/Production).
- [x] Retirer `data/raw/*.csv` du `.gitignore` (#39). Fait : aucune règle du `.gitignore` n'ignore plus `data/raw/`.
- [ ] (Optionnel) Un entraînement supplémentaire sans `AGE` ni `EDUCATION`, tracé dans MLflow, pour appuyer #7.
- [x] Contrats mis à jour en v1.2 (`MODEL_ALIAS`, procédure #40).
- [x] Backend MLflow (#36), CI (#37), données brutes (#39), promotion et rollback (#40) : définis et confirmés par B.

## 11. Historique des versions

| Version | Changements |
|---|---|
| v1 | Tableau initial de 25 propositions |
| v2 | Jeu de test fixe + CV sur train (#11) ; suppression de `class_weight` (#14) ; définition du positif (#16) ; planchers absolus dans la gate (#17) ; DVC retenu (#12) ; variables sensibles : `AGE` et `EDUCATION` gardées, `SEX` et `MARRIAGE` exclues (#6, #7) ; formule des seuils corrigée (section 7) ; deux règles d'alerte distinctes (#26) ; dérive en deux scénarios (#25) ; WSL2 et `make` (#30) ; README en français (#32) ; schémas SQL (annexe) |
| v3 | Dérive en trois scénarios, dont une vraie dégradation par concept drift (#25) ; fichier d'audit avec `ID` (#38, #4) ; schémas brut/nettoyé (#10) ; backend MLflow (#36) et CI (#37) ajoutés ; mise en production par alias comme mécanisme unique (#24) ; webhook minimal et nombre minimal de feedbacks (#26) ; capacité d'examen comme contrainte principale (#15, section 7) ; renvoi de section corrigé (#15) ; validation du sujet (#35) ; MD5 de DVC et SHA256 distinguées (#3, #12) |
| v4 | Toutes les décisions « À valider » confirmées par B ; #35 reste « À faire » (professeur) ; corrections #6, #7, #25b, #27 ; **#36** backend MLflow décidé (service dans compose, accès HTTP) ; **#37** CI définie (4 contrôles, mêmes cibles Make qu'en local) ; **#39** (nouveau) fichier brut versionné dans le dépôt avec SHA256 vérifiée ; **#40** (nouveau) commande unique de promotion avec test de fumée, restauration automatique de l'alias en cas d'échec, et rollback symétrique (réécrit en v5 selon les contrats de B) ; ligne « mise en production » ajoutée aux fonctionnalités limitées |
| v5 | **Alignée sur les contrats v1.2 de B.** #40 réécrit (A : `promote.py` jusqu'à `staging` ; B : `release.py`, `rollback.py`) ; **#41** (nouveau) versions communes, `common/preprocessing.py` en fonctions nommées, signature documentaire (n, 2) ; **#42** (nouveau) test WAL en J1 puis lecture directe en lecture seule ou export par le conteneur ; **#43** (nouveau) deux lots de feedback disjoints et journal de rejeu ; précisions : gate qui ignore le modèle factice (#17), paramètres `accept_below`/`reject_from` et tag `test_set_sha256` (#18), `MODEL_ALIAS` et jeton admin (#19), règles SQLite (#22), lots de rejeu (#23, #25, #26), fenêtre glissante du PSI (#27), scripts de promotion (#37) |
| v6 | **Étape 4 :** coûts du jeu B (Ca = 100, Cr = 30, Cm = 18) et seuils 0,18 / 0,40 (#15) ; valeurs de la gate (#17) ; section 7 complétée ; `configs/costs.yaml`, `configs/thresholds.yaml` dérivé des coûts, `configs/gate.yaml` créé |
| v7 | **Étape 6 :** modèle final HistGradientBoosting choisi par une règle écrite avant les résultats (#5, `reports/model_comparison.md`) ; `positive_definition` stricte (#45) ; gate DVC `--report-only` (#46) ; verdict réutilisé par `promote.py` (#47) ; format du fichier de référence de la dérive (#48) ; limite connue de l'étape 4 levée (section 7). À relire par B |
| v8 | **Étape 7 :** audit d'équité léger (#49, #52, #53), model card générée et obligatoire pour `promote.py` (#50), sorties explicites en cas de rejet (#51) ; étapes DVC `audit` et `model_card` |
| v9 | **Étape 8 :** intégration du vrai modèle dans le service : outils de vérification en lecture seule (#58), appels de vérification écrits dans `predictions` (#56), contrat du modèle v1.3 et tag `contract_version` inchangé (#55), pas de test de rollback avant une seconde release (#57), intégration réussie de la version 4 (#54), écart des planchers de la gate à décider (#59). À relire par B |
| v10 | **Étape 9 :** boucle de vie : planchers de la gate rouverts avant tout candidat (#59), validation de l'export de B plutôt que lecture de la base (#60), jeu de réentraînement (#61), un seul essai par scénario (#62), distribution de référence (#63), sorties isolées (#64), scénario 3 par rollback manuel (#65), répétition à blanc non probante (#66). À relire par B |
| v11 | **Étape 10 :** mises en cohérence avant le rendu : points ouverts cochés avec leur preuve, calendrier des jalons supprimé, #35 sans objet, nom du lot de réentraînement (#70), statut des contrats, présentation en tête du README, rapport final dans `docs/rapport.md`. À relire par B |

### Mise en œuvre de la décision #37 — Hamza

**Date :** 2026-12-09

**Statut :** Implémenté — validation sur GitHub Actions.

Le workflow `.github/workflows/ci.yml` définit quatre jobs
indépendants :

1. Lint avec Ruff.
2. Tests des données et du modèle.
3. Tests API.
4. Validation Docker Compose et construction de l'image API.

Les jobs Python utilisent la version 3.11 ainsi que les
dépendances verrouillées dans requirements.txt.

La CI utilise des fixtures versionnées et ne dépend pas
d'un registre MLflow actif.

Le workflow est déclenché à chaque Pull Request vers main,
à chaque push sur main et manuellement.

Un scénario d'échec contrôlé permet de démontrer la détection
automatique d'une violation des règles Ruff.

La mise en production reste manuelle et contrôlée par
les scripts de promotion et de release.

Les preuves d'exécution sont conservées dans
evidence/hamza/step8/.

### Mise en œuvre de la décision #40 — Hamza

**Statut :** Implémenté et validé en intégration.

L'implémentation de la mise en production contrôlée repose sur :

- `scripts/smoke_test.py` : validation technique du candidat.
- `scripts/release.py` : contrôle de la gate, déplacement de
  l'alias production et rechargement du modèle.
- `tests/api/test_release.py` : tests automatisés des scénarios
  nominaux et dégradés.
- `reports/release_log.md` : journal des mises en production.

Le candidat est testé sur une instance temporaire avec
`MODEL_ALIAS=staging` et `LOG_PREDICTIONS=false`.

En cas d'échec du rechargement, le script restaure l'ancien
alias production et vérifie la version effectivement servie.

**Validation locale :**

- Refus de mise en production en l'absence d'un alias staging.
- Vérification de l'absence de modification de la production.
- Tests automatisés des scénarios de mise en production,
  de refus et de récupération.

**Validation opérationnelle :**

L'intégration du modèle réel a été réalisée par Brahim
sur son environnement local.

- Smoke test staging : PASSED (version 4).
- Release : SUCCESS (version 1 vers version 4).
- Alias production et staging : version 4.
- Tag previous_production_version : version 1.
- Cohérence entre le registre et le service de prédiction.
- Vérification des probabilités sur 28 observations.

Les preuves d'intégration sont conservées dans
evidence/step8/.

### Rejeu du feedback et isolation des simulations — Hamza

**Références :** décisions #23, #25, #42 et #43.

Le rejeu des lots historiques est réalisé par
scripts/replay_feedback.py via les routes /predict et /feedback.

Chaque rejeu dispose d'un journal distinct permettant de
relier l'ID source au request_id produit par l'API.

Les lots feedback_train et feedback_monitor restent séparés.

Les simulations utilisent une instance temporaire du service,
connectée au registre MLflow, avec une base SQLite distincte
pour chaque exécution.

Cette isolation évite la suppression de l'historique de
production et le mélange des différents scénarios.

L'export des feedbacks est réalisé en lecture seule depuis
le conteneur API grâce à scripts/export_feedback.py et à
la commande make export-feedback.

Le concept drift est simulé par inversion reproductible
d'une fraction configurable des labels du lot de monitoring.

Les labels simulés ne sont pas utilisés pour le réentraînement.

### Mise en œuvre du rollback — Hamza

**Références :** décisions #20 et #40.

Le rollback est implémenté dans scripts/rollback.py.

La version cible est déterminée dynamiquement à partir
du tag previous_production_version de la version en production.

Le mécanisme vérifie la cohérence entre l'API et le registre
avant de modifier l'alias production.

Le rechargement du modèle est effectué via /admin/reload.

En cas d'échec, une opération de compensation tente de
rétablir la version initialement en service.

Le paramètre expected-current permet de refuser les
demandes de rollback concernant une version obsolète.

Le mode dry-run permet de vérifier la version cible sans
modifier le registre.

Les opérations sont enregistrées dans reports/release_log.md.

Le rollback ne modifie ni l'alias staging, ni les modèles
enregistrés, ni l'historique des prédictions.

Le déclenchement est manuel à ce stade. L'automatisation
sera intégrée ultérieurement avec Alertmanager.

La procédure d'exploitation est documentée dans
docs/runbook.md.

**Statut :** Implémenté et validé en intégration.

**Résultats opérationnels :**

La validation réelle du mécanisme de rollback a été
effectuée par Brahim.

- Dry-run : version 4 vers version 1.
- Rollback : SUCCESS.
- Version servie après rollback : version 1.
- Alias staging conservé sur la version 4.
- Smoke test après rollback : PASSED.
- Redéploiement : SUCCESS, version 1 vers version 4.
- Version finale en production : version 4.

Le scénario démontre la réversibilité du service et
la cohérence entre les alias MLflow et le modèle
effectivement chargé.

Le rollback a été déclenché manuellement.
Son automatisation reste prévue avec Alertmanager.

Preuves : evidence/hamza/step10/.

### Mise en œuvre de la décision #27 — Hamza


L'instrumentation du service repose sur prometheus-client.

Les requêtes HTTP, les latences et les erreurs sont
mesurées par un middleware FastAPI.

Les prédictions et les feedbacks sont comptabilisés
après leur traitement réussi.

La version actuellement chargée est exposée par model_info.

Le rappel et le score de Brier sont calculés à partir
des prédictions jointes à leurs labels réels dans SQLite.

Les performances sont regroupées par version du modèle.

Le calcul est activé uniquement sur une instance contenant
un lot de monitoring isolé, conformément à la décision #43.

Prometheus collecte les métriques toutes les 15 secondes.

Les données internes de prédiction ne sont pas exposées
individuellement dans les labels Prometheus.

Le calcul PSI et les alertes seront intégrés dans
les étapes suivantes.

### Mise en œuvre du monitoring de dérive — Hamza

**Références :** décisions #26 et #27, contrat du modèle
et format de reference_distribution.json.

Le PSI est calculé par feature à partir des valeurs
brutes journalisées dans SQLite.

La fenêtre glissante contient au maximum les 500 dernières
prédictions de la version surveillée.

Un minimum de 100 observations est nécessaire.

Les variables numériques utilisent les bornes de référence
avec np.searchsorted et side="left".

Les variables catégorielles utilisent les catégories
légales du contrat API.

Un epsilon de 1e-6 est appliqué au moment du calcul,
avec renormalisation des distributions.

Le service charge la référence associée à la version
effective du modèle, y compris après un rechargement
ou un rollback.

Les références absentes sont signalées sans arrêter
le service de prédiction.

Les seuils 0,10 et 0,25 sont retenus comme heuristiques
initiales de surveillance.

Une dérive significative déclenche une investigation
et éventuellement une décision de réentraînement,
mais pas un rollback automatique.

La validation technique utilise des scénarios isolés
et reproductibles.

### Mise en œuvre du tableau de bord Grafana — Hamza

Références : décisions #26 et #27.

Grafana est intégré à Docker Compose avec une version
d'image fixée.

La source de données Prometheus et le tableau de bord
sont provisionnés automatiquement depuis des fichiers
versionnés dans Git.

Le tableau de bord centralise trois catégories
d'indicateurs :

- Santé et performances techniques du service.
- Comportement et performances du modèle.
- Dérive des distributions des features.

Un sélecteur permet de distinguer l'instance de
production de l'instance de simulation.

Les métriques de dérive sont accompagnées d'indicateurs
de disponibilité, de volume et de provenance.

Les seuils PSI de 0,10 et 0,25 permettent de distinguer
une situation stable, une dérive modérée et une dérive
significative.

L'absence de données ne doit pas être interprétée comme
une absence de dérive.

La visualisation ne déclenche aucune modification
automatique du registre de modèles.

L'intégration d'Alertmanager et du webhook de décision
est prévue dans l'étape suivante.

Preuves : evidence/hamza/step13/.

### Mise en œuvre du webhook de décision — Hamza

Référence : décision #26.

Les notifications Alertmanager sont transmises à un
service FastAPI dédié et authentifié.

Le moteur de décision distingue les alertes relatives
à la disponibilité, à la dérive des données et à la
dégradation des performances.

Les décisions sont conservées dans un journal SQLite
persistant.

L'identification des événements repose sur le
fingerprint, la date de démarrage et le statut.

Une contrainte d'unicité permet d'ignorer les
notifications répétées, y compris après redémarrage.

Les alertes simulées ne peuvent pas déclencher une
modification de la production.

Une dérive des données entraîne une investigation
et non un rollback.

L'exécution automatique du rollback sera intégrée
après validation des mécanismes de protection.

Preuves : evidence/hamza/step14/.

### Sécurisation du rollback automatique — Hamza

Référence : décision #26.

Le webhook réutilise le mécanisme de rollback
existant sans modifier les conditions de promotion.

Les alertes ne suffisent pas à autoriser une action.

Le contrôleur vérifie indépendamment les métriques
Prometheus, la version active, le volume de feedback
et la cible du registre MLflow.

Le seuil minimal de feedback est fixé initialement
à 200 observations, avec au moins 30 observations
dans chaque classe.

Le rollback automatique exige simultanément un
rappel inférieur à 0,56 et un Brier supérieur à 0,20.

Les modèles factices et non validés sont exclus
des cibles de restauration automatique.

Une réservation persistante protège contre
l'exécution répétée d'un rollback.

Une tentative interrompue ou échouée nécessite
une intervention manuelle.

Le rollback automatique demeure désactivé par
défaut et les simulations ne modifient jamais
l'alias de production.

Preuves : evidence/hamza/step14/.

### Validation des scénarios de monitoring — Hamza

Référence : décisions #25, #26 et #43.

Le modèle entraîné est évalué sur un lot de
monitoring indépendant par identifiants.

Le scénario nominal et le scénario concept drift
utilisent le même échantillon et la même graine.

Le scénario de changement de population modifie
la représentativité des clients en retard de
paiement sans modifier les données originales.

L'inversion des labels constitue une simulation
artificielle de concept drift.

Les scénarios permettent de distinguer une dérive
des distributions d'entrée d'une dégradation
des performances du modèle.

Les décisions opérationnelles sont journalisées
sans modification de l'alias de production.

Les résultats et limites expérimentales sont
consignés dans le rapport de comparaison.

Preuves : evidence/hamza/step14/scenarios/.

### Décision — Séparation entre alerte et autorisation de rollback

**Décision :** Une alerte de dégradation déclenche une investigation, mais n'autorise pas automatiquement un changement de version.

**Justification :** Une alerte peut être causée par un échantillon insuffisant, une simulation, une erreur de collecte ou une dégradation temporaire.

**Solution retenue :** Conditions de rollback cumulatives, vérification indépendante des métriques, contrôle de la version cible et journalisation des refus.

**Preuves :**
- `monitoring/webhook/rollback_controller.py`
- `evidence/hamza/step14/scenarios/performance_decisions.json`
- `evidence/hamza/step14/scenarios/final_registry.txt`

**Statut :** Implémentée et testée, avec validation du chemin nominal automatique par simulation.

### Décision — Isolation des scénarios de simulation

**Décision :** Exécuter les scénarios de monitoring sur une instance API et une base de données isolées.

**Justification :** Éviter la contamination du feedback de production et empêcher un scénario artificiel de déclencher une action destructive.

**Résultat :** L'alerte de dégradation simulée est reçue et la décision `ROLLBACK_REFUSED_SIMULATION` est enregistrée. Aucun rollback automatique n'est tenté.

**Preuves :**
- `evidence/hamza/step14/scenarios/comparison.md`
- `evidence/hamza/step14/scenarios/performance_decisions.json`
- `evidence/hamza/step14/scenarios/final_production_health.json`

**Statut :** Validée.

### Décision — Complémentarité du PSI et des métriques de performance

**Décision :** Combiner le monitoring des distributions des données avec le suivi des performances basé sur les feedbacks.

**Justification :** Une dérive de concept peut modifier la relation entre les variables et la cible sans modifier les distributions des variables.

**Résultats :** Entre le scénario stable et le concept drift, le PSI reste identique sur les 21 variables, alors que le rappel passe de 78,05 % à 28,65 % et le score de Brier de 0,136381 à 0,587331.

**Preuve :**
`evidence/hamza/step14/scenarios/comparison.md`

**Statut :** Validée expérimentalement.

## Distinction entre quality gate et seuils opérationnels

Le rappel minimal de la quality gate est fixé à 0,68
pour l'acceptation des nouveaux modèles.

Le dispositif de monitoring conserve un seuil d'alerte
critique à 0,56 pour le rappel et à 0,20 pour le score
de Brier.

Cette distinction permet de séparer les exigences
d'acceptation d'un nouveau modèle de la détection
d'une dégradation importante en exploitation.

Une valeur de rappel comprise entre 0,56 et 0,68
constitue une zone de vigilance nécessitant un suivi
des performances, sans déclenchement automatique
d'une alerte sur le seul critère du rappel.

Ces seuils opérationnels constituent un choix
expérimental du projet et ne résultent pas
d'une validation sur des données réelles de production.

Le rollback automatique reste soumis à des conditions
cumulatives supplémentaires et est désactivé par défaut.

## feedback_train vs feedback_retrain

Le nom canonique du lot destiné au réentraînement
est `feedback_retrain`.

Le nom `feedback_train`, utilisé dans certains journaux
de rejeu historiques, désigne le même lot.

Les preuves historiques sont conservées sans modification.
Les nouveaux rejeux utilisent le nom `feedback_retrain`.