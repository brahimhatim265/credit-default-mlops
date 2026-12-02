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
| 5 | Modèle | Régression logistique (référence) puis HistGradientBoosting. Un seul modèle final. Pas de deep learning. | A | Décidé | 2026-12-01 | Confirmé par B (v4) |
| 35 | Validation du sujet | Sujet validé en amont par le professeur (exigé par le sujet). | A+B | À faire |  | Preuve à placer dans `evidence/` (e-mail ou capture). Ne dépend pas de B : à obtenir du professeur. |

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
| 15 | Matrice de coûts et seuils | Seuils **déduits de la matrice de coûts** (voir section 7), pas fixés à la main. Stockés dans `configs/thresholds.yaml` (source unique, lue par l'API et par la gate). Valeurs provisoires 0,30 / 0,60 jusqu'au calcul. Contrainte métier : l'examen manuel traite au plus 20 à 25 % des demandes ; cette capacité est la contrainte principale et les coûts en sont le reflet implicite (voir section 7). Calibration des seuils sur les prédictions out-of-fold du train, jamais sur le test. | A | À fixer (J2) |  |  |
| 16 | Définition du « positif » | Pour rappel et précision : **positif = score ≥ `accept_below`** (client non accepté automatiquement). Défini une fois dans `configs/gate.yaml` et dans le rapport. | A | Décidé | 2026-12-01 |  |
| 17 | Quality gate | Promotion en `production` seulement si **toutes** les conditions sont vraies : (1) PR-AUC ≥ PR-AUC(production) − tolérance (la production de référence **ignore les versions `dummy=true`** : le modèle factice n'a pas de métriques ; s'il n'y a que lui, la condition 1 est sautée) ; (2) rappel ≥ X ; (3) précision ≥ Y ; (4) PR-AUC ≥ plancher absolu (le premier modèle n'a pas de production à laquelle se comparer) ; (5) tests de données et de modèle verts. Valeurs de X, Y, tolérance et planchers dans `configs/gate.yaml`. **Ordre de calcul** : calibration → seuils → X et Y (ils dépendent de la définition du positif). Les valeurs sont fixées à partir du modèle de référence, justifiées dans ce fichier, et **jamais ajustées uniquement pour passer la gate**. En cas d'échec : non-promotion, rapport dans `reports/` indiquant la condition en échec, ligne dans ce journal. | A | À fixer (J2) |  |  |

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
| Ca | | | |
| Cr | | | |
| Cm | | | |
| Seuil `accept_below` | | | |
| Seuil `reject_from` | | | |
| Part d'examen manuel observée (CV train) | | | |
| Calibration vérifiée (Brier / courbe) | | | |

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

- [ ] **#15 et #17** : calculer calibration, coûts, seuils, puis X, Y, tolérance et planchers (étape 4, J2). Ces valeurs se calculent, elles ne se décident pas à l'avance.
- [ ] **#35** : faire valider le sujet par le professeur et archiver la preuve dans `evidence/`.
- [ ] **Valeurs à fixer par B dans le runbook** : fenêtre N du PSI (500 en exemple), nombre minimal d'échantillons du PSI, nombre minimal de feedbacks de la règle 2 de #26.
- [ ] **J1 (B avec A)** : test WAL décrit en #42, résultat archivé dans `evidence/` ; si échec, `serving/export_feedback.py` et `make export-feedback`.
- [ ] **B** : mettre à jour les en-têtes des contrats (« proposition à valider » → « confirmé ») et la mention « à fixer en J1 » de `contract_model.md` §1 (#36 est décidé).
- [ ] Mettre à jour le tableau de répartition (alias à la place de Staging/Production).
- [ ] Retirer `data/raw/*.csv` du `.gitignore` (#39).
- [ ] (Optionnel) Un entraînement supplémentaire sans `AGE` ni `EDUCATION`, tracé dans MLflow, pour appuyer #7.
- [x] Contrats mis à jour en v1.2 (`MODEL_ALIAS`, procédure #40).
- [x] Backend MLflow (#36), CI (#37), données brutes (#39), promotion et rollback (#40) : définis et confirmés par B.

### Calendrier des jalons (à renseigner)

| Jalon | Date |
|---|---|
| J1 (cadrage, contrats, squelette) | |
| J2 (modèle factice livré par A) | |
| Milieu (pipeline + gate / API + Docker + CI) | |
| Intégration | |
| Fin (boucle feedback → réentraînement → promotion/rollback) | |
| Dernière semaine (rapport, preuves, répétition) | |
| Soutenance | |

## 11. Historique des versions

| Version | Changements |
|---|---|
| v1 | Tableau initial de 25 propositions |
| v2 | Jeu de test fixe + CV sur train (#11) ; suppression de `class_weight` (#14) ; définition du positif (#16) ; planchers absolus dans la gate (#17) ; DVC retenu (#12) ; variables sensibles : `AGE` et `EDUCATION` gardées, `SEX` et `MARRIAGE` exclues (#6, #7) ; formule des seuils corrigée (section 7) ; deux règles d'alerte distinctes (#26) ; dérive en deux scénarios (#25) ; WSL2 et `make` (#30) ; README en français (#32) ; schémas SQL (annexe) |
| v3 | Dérive en trois scénarios, dont une vraie dégradation par concept drift (#25) ; fichier d'audit avec `ID` (#38, #4) ; schémas brut/nettoyé (#10) ; backend MLflow (#36) et CI (#37) ajoutés ; mise en production par alias comme mécanisme unique (#24) ; webhook minimal et nombre minimal de feedbacks (#26) ; capacité d'examen comme contrainte principale (#15, section 7) ; renvoi de section corrigé (#15) ; validation du sujet (#35) ; MD5 de DVC et SHA256 distinguées (#3, #12) |
| v4 | Toutes les décisions « À valider » confirmées par B ; #35 reste « À faire » (professeur) ; corrections #6, #7, #25b, #27 ; **#36** backend MLflow décidé (service dans compose, accès HTTP) ; **#37** CI définie (4 contrôles, mêmes cibles Make qu'en local) ; **#39** (nouveau) fichier brut versionné dans le dépôt avec SHA256 vérifiée ; **#40** (nouveau) commande unique de promotion avec test de fumée, restauration automatique de l'alias en cas d'échec, et rollback symétrique (réécrit en v5 selon les contrats de B) ; ligne « mise en production » ajoutée aux fonctionnalités limitées |
| v5 | **Alignée sur les contrats v1.2 de B.** #40 réécrit (A : `promote.py` jusqu'à `staging` ; B : `release.py`, `rollback.py`) ; **#41** (nouveau) versions communes, `common/preprocessing.py` en fonctions nommées, signature documentaire (n, 2) ; **#42** (nouveau) test WAL en J1 puis lecture directe en lecture seule ou export par le conteneur ; **#43** (nouveau) deux lots de feedback disjoints et journal de rejeu ; précisions : gate qui ignore le modèle factice (#17), paramètres `accept_below`/`reject_from` et tag `test_set_sha256` (#18), `MODEL_ALIAS` et jeton admin (#19), règles SQLite (#22), lots de rejeu (#23, #25, #26), fenêtre glissante du PSI (#27), scripts de promotion (#37) |
