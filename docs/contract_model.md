# Contrat du modèle — Credit Default Model (v1.2)

> Fichier : `docs/contract_model.md`
> Complète `docs/contract_api.md`. Ensemble, ils remplacent le contrat d'interface unique de la v1.0.
> **Statut : proposition à valider par A et B.** Toute modification = PR relue par l'autre + une ligne dans `decisions/decisions.md` + incrément de version.
> Propriétaire : **A** (données, modèle, registre). Lecteur principal : **B** (API, monitoring, rollback).
> Références : décisions #5–#20, #24, #36, #38.

---

## 1. Identité et registre

| Élément | Valeur |
|---|---|
| Nom dans le registre | `credit_default_model` |
| Alias | `staging` (candidat ayant passé la gate) et `production` (servi par l'API) |
| URI de chargement par l'API | `models:/credit_default_model@production` (alias configurable par `MODEL_ALIAS` : `staging` pour le test de fumée) |
| Cible | `default` (1 = défaut le mois suivant) |
| Variables | 21 (voir section 2) |

Les alias remplacent les « stages » Staging/Production de MLflow, dépréciés : à expliquer dans le rapport (décision #18). Les versions de Python, de scikit-learn et de MLflow sont verrouillées dans `requirements.txt`, et **identiques** dans l'environnement d'entraînement et dans l'image de l'API (sinon le chargement du modèle sérialisé peut échouer ou donner des résultats différents) ; la version de MLflow gère les alias.

**Backend MLflow (décision #36, à fixer en J1).** Ce contrat est rédigé pour l'option **serveur MLflow dans `docker compose`** :

| Contexte | `MLFLOW_TRACKING_URI` |
|---|---|
| Depuis un conteneur (API, pipeline dockerisé) | `http://mlflow:5000` |
| Depuis WSL (pipeline lancé à la main) | `http://localhost:5000` |

Le serveur est lancé avec le proxy d'artefacts (`--serve-artifacts`) : les clients lisent et écrivent les artefacts via HTTP et n'ont pas besoin de partager des chemins de fichiers. Avec un simple fichier `mlflow.db` dans un volume partagé, les chemins d'artefacts enregistrés sont ceux de la machine qui a écrit, et le chargement depuis l'autre conteneur peut échouer. Si vous retenez cette seconde option, seule cette section change.

## 2. Interface d'entrée

Le modèle reçoit un **DataFrame pandas d'une ou plusieurs lignes**, avec exactement ces colonnes, dans cet ordre :

| # | Colonne | Type pandas | Remarque |
|---|---|---|---|
| 1 | `LIMIT_BAL` | float64 | |
| 2 | `AGE` | int64 | |
| 3 | `EDUCATION` | int64 | Valeur brute 0 à 6 |
| 4–9 | `PAY_1` … `PAY_6` | int64 | `PAY_1` = `PAY_0` du fichier UCI |
| 10–15 | `BILL_AMT1` … `BILL_AMT6` | float64 | Valeurs négatives possibles |
| 16–21 | `PAY_AMT1` … `PAY_AMT6` | float64 | |

Règles :
- Entrées **brutes**, non transformées : tout le prétraitement est **dans le Pipeline** (section 3).
- `SEX`, `MARRIAGE` et `ID` ne sont **pas** des entrées du modèle (décisions #4, #7, #38).
- L'API construit le DataFrame avec ces dtypes explicites. Le chargement par `mlflow.sklearn.load_model` **ne vérifie pas** la signature MLflow (seul `pyfunc` le fait) : les types sont garantis par la validation Pydantic de l'API et par ces dtypes explicites ; la signature (section 4) sert de documentation et est contrôlée par un test.
- Aucune valeur manquante n'est attendue.

## 3. Artefact et sortie

**Format** : un **MLflow Model** (flavor `sklearn`) contenant **un seul objet `sklearn.pipeline.Pipeline`** :

1. Nettoyage de `EDUCATION` : 0, 5, 6 → 4 (décision #9). Réalisé par une fonction **nommée** (jamais une `lambda`, qui ne se sérialise pas), définie dans un module partagé importable par l'API (paquet du projet installé dans l'image de l'API, ou `code_paths` à l'enregistrement).
2. Prétraitement (mise à l'échelle pour la régression logistique, sélection des colonnes par nom). **Ajusté sur le train uniquement.**
3. Modèle (régression logistique de référence, puis HistGradientBoosting). **Sans `class_weight`** (décision #14).
4. Calibration des probabilités si la courbe de calibration l'exige (sigmoïde ou isotonique, par CV sur le train).

Le dossier de l'artefact contient les fichiers générés par MLflow (`MLmodel`, fichier de modèle sérialisé, `requirements`, signature) et deux fichiers ajoutés par A : `reference_distribution.json` (section 6) et `model_card.md` (innovation A, décision #28). Le nom exact du fichier sérialisé dépend de la version de MLflow : **personne ne le charge directement**, tout passe par `mlflow.sklearn.load_model`.

**Sortie utilisée** : `pipeline.predict_proba(X)[:, 1]` = **probabilité de défaut calibrée**, dans [0, 1]. Les seuils de décision et les formules de coûts n'ont de sens que si cette probabilité est calibrée (Brier et courbe de calibration vérifiés avant de fixer les seuils).

## 4. Signature MLflow

Enregistrée avec chaque version (`infer_signature` sur un échantillon de train) :

- **Entrées** : les 21 colonnes de la section 2 ; types `double` pour les float, `long` pour les entiers.
- **Sortie** : matrice de `double` de forme (n, 2), sortie de `predict_proba` ; la **colonne 1** est la probabilité de défaut utilisée par l'API.

Un test (`tests/model/`) vérifie que la signature enregistrée correspond à la liste de la section 2.

## 5. Métadonnées enregistrées avec chaque entraînement

| Type | Clé | Contenu |
|---|---|---|
| params | `model_type`, hyperparamètres, `seed` (42), `split` (70/15/15) | |
| params | `accept_below`, `reject_from` | Lus dans `configs/thresholds.yaml` au moment de l'entraînement : `recall_at_threshold` et `precision_at_threshold` en dépendent, et ils permettent de retrouver les seuils utilisés pour la gate, y compris après un rollback |
| metrics | `pr_auc`, `recall_at_threshold`, `precision_at_threshold`, `f1_at_threshold`, `brier` | Mesurées sur le **jeu de test fixe**, une seule fois par candidat (décision #11) |
| tags | `git_commit`, `data_sha256`, `dvc_lock_hash` | Traçabilité données, code, modèle |
| tags | `contract_version` | `1.2` |
| tags | `test_set_sha256` | Empreinte du jeu de test fixe : la gate compare à la production sur le même test |
| tags | `gate_status` | `passed` ou `rejected` |
| tags | `previous_production_version` | Posé au moment de la promotion ; sert au rollback (section 7) |
| tags | `dummy` | `true` pour le modèle factice (section 8) |
| artefacts | `gate_report.json` | Condition par condition, valeur mesurée, seuil, résultat |
| artefacts | `reference_distribution.json`, `model_card.md` | Voir plus haut |

## 6. Distribution de référence pour la dérive

A produit, pour chaque version du modèle, `reference_distribution.json` calculé sur le **train** : pour chaque feature numérique, les bornes de 10 intervalles (déciles) et la proportion de lignes par intervalle. B s'en sert pour calculer le PSI exposé dans `model_feature_drift` (`contract_api.md`, section 7). Pour les variables à peu de valeurs (`PAY_*`, `EDUCATION`), les intervalles sont les valeurs elles-mêmes. Pour les autres variables : bornes de déciles **dédoublonnées** (beaucoup de valeurs identiques, notamment des zéros dans `PAY_AMT*`), intervalles **ouverts aux extrémités** (une valeur hors de la plage du train tombe dans l'intervalle extrême) et un epsilon sur les proportions pour éviter `log(0)` dans le calcul du PSI. Le PSI est calculé par B sur une fenêtre glissante (`contract_api.md`, section 7).

## 7. Seuils, gate et cycle de vie

### 7.1 Fichiers de configuration (sources uniques)

`configs/thresholds.yaml` : lu par l'API **et** par la gate.
```yaml
version: 1
accept_below: 0.30   # provisoire, à calculer en J2 (décision #15)
reject_from: 0.60    # provisoire
```

`configs/gate.yaml` : lu par le pipeline et par les tests.
```yaml
version: 1
positive_definition: "score >= accept_below"   # décision #16
tolerance_pr_auc: null     # à fixer (J2)
min_pr_auc: null           # plancher absolu, à fixer (J2)
min_recall: null           # X, à fixer (J2)
min_precision: null        # Y, à fixer (J2)
```

La gate **refuse de s'exécuter** si une valeur vaut `null` : on ne promeut jamais avec un seuil non défini. Ordre de calcul (décision #17) : calibration → seuils → X et Y. Les valeurs ne sont **jamais ajustées uniquement pour passer la gate**.

### 7.2 Quality gate (A)

Un candidat n'obtient l'alias `staging` que si **toutes** les conditions sont vraies :

1. PR-AUC ≥ PR-AUC(production) − `tolerance_pr_auc` (ignorée s'il n'y a pas de production ; une version taguée `dummy=true` n'est **pas** une production de référence) ;
2. PR-AUC ≥ `min_pr_auc` ;
3. rappel ≥ `min_recall` (positif = score ≥ `accept_below`, sur le jeu de test) ;
4. précision ≥ `min_precision` (même définition) ;
5. tests de données et de modèle verts.

### 7.3 Promotion et retour arrière

```
entraînement (pipeline A)
   │  run MLflow : paramètres, métriques, gate_report.json
   ▼
gate (A) ──échec──► NON-PROMOTION
   │                 · run MLflow tagué gate_status=rejected, rien enregistré dans le registre
   │                 · rapport dans reports/
   │                 · ligne dans decisions/
   ▼ succès
enregistrement de la version + alias `staging`
   ▼
test de fumée (B) : /health + quelques /predict sur une instance MODEL_ALIAS=staging, LOG_PREDICTIONS=false
   ▼
tag previous_production_version (sur la nouvelle version) = version actuelle ; alias `production` = nouvelle version
   ▼
POST /admin/reload
```

**Rollback** : lire `previous_production_version` sur la version en production, replacer l'alias `production` sur cette version, appeler `/admin/reload`. Preuve : journal de décision, capture, test. Une version rejetée par la gate n'est jamais enregistrée : la preuve de non-promotion est le run MLflow tagué `rejected` plus `gate_report.json`.

Propriétaires des scripts : `scripts/promote.py` (A : gate, enregistrement et alias `staging`) ; `scripts/release.py` (B : test de fumée, tag `previous_production_version`, alias `production`, `/admin/reload`) ; `scripts/rollback.py` (B).

## 8. Modèle factice (jalon J2)

Sert à débloquer B. `scripts/make_dummy_model.py` (A) produit un Pipeline **conforme à ce contrat** : mêmes 21 colonnes, même signature, sortie `predict_proba` dans [0, 1] (par exemple une régression logistique entraînée sur un petit échantillon).

- Enregistré dans le registre sous `credit_default_model`, alias `production`, tag `dummy=true`. La gate l'ignore comme production de référence (section 7.2).
- En CI, les tests de l'API chargent à la place un fichier de test `tests/fixtures/dummy_model.joblib` (aucun serveur MLflow nécessaire).
- Le modèle factice est remplacé par le vrai modèle à l'intégration (jalon « Intégration »).

## 9. Données de réentraînement (A lit ce que B écrit)

A lit la table `predictions` jointe à `feedback` (schéma dans `contract_api.md`, section 6), **en lecture seule** (ou, si le test WAL de J1 échoue, via l'export fourni par B, voir `contract_api.md`, section 6), et exporte `data/feedback/feedback_YYYYMMDD.csv` avec les colonnes :

```
request_id, <les 21 features dans l'ordre canonique>, default, model_version, timestamp
```

où `default` = `true_label`. Règles :
- Le **jeu de test reste fixe** : les lignes de feedback viennent du lot de 15 % et ne sont jamais mélangées au test (décision #11).
- Le réentraînement utilise train + feedback ; la gate évalue toujours sur le même test.
- Le feedback est **simulé** (rejeu du lot, décision #23) : à signaler dans le rapport.
- Si le modèle est entraîné sur le lot de feedback, ces mêmes lignes ne sont **pas rejouées** pour mesurer sa performance par feedback (résultats gonflés) : la règle de rollback s'appuie sur des données issues des scénarios simulés (décision #25).

## 10. Fichier d'audit (hors modèle, décision #38)

`data/audit/audit_columns.csv` : `ID`, `SEX`, `MARRIAGE`, `AGE`, `EDUCATION`, produit **avant** le retrait de `ID`. Le split conserve `ID` (hors variables d'entrée) pour joindre ces colonnes aux lignes du test lors de l'audit d'équité. `SEX` et `MARRIAGE` ne sont jamais transmises à l'API ni stockées en base.

## 11. Tests de modèle attendus (`tests/model/`)

- La signature enregistrée = les 21 colonnes de la section 2, et la sortie de forme (n, 2).
- `predict_proba` sur un DataFrame valide : forme (n, 2), valeurs dans [0, 1], pas de NaN.
- `EDUCATION` = 0, 5, 6 donne le même score que `EDUCATION` = 4 (à autres valeurs égales).
- Déterminisme : deux entraînements avec la même seed donnent les mêmes métriques.
- Absence de fuite : aucune ligne commune entre train, test et feedback ; le prétraitement est ajusté sur le train seul.
- Le modèle factice respecte la même interface que le vrai modèle.
- Le nettoyage de `EDUCATION` se sérialise et se recharge dans un environnement propre (pas de `lambda`).
- La gate ignore une version `dummy=true` comme production de référence.

## 12. Historique

| Version | Changements |
|---|---|
| v1.0 | Contrat d'interface unique (19 features) |
| v1.1 | Contrat scindé (API / modèle) ; 21 features ; nettoyage de `EDUCATION` dans le Pipeline ; gate à cinq conditions avec refus d'exécution si une valeur est `null` ; promotion par alias avec `previous_production_version` pour le rollback ; `reference_distribution.json` pour la dérive ; export de feedback ; fichier d'audit |
| v1.2 | `MODEL_ALIAS` (chargement de `staging`) ; versions Python/scikit-learn/MLflow identiques en entraînement et en service ; fonction nommée et module partagé pour le nettoyage de `EDUCATION` ; correction sur la signature (non vérifiée par `sklearn.load_model`) et sortie (n, 2) ; seuils et `test_set_sha256` tracés dans chaque run ; `dummy=true` ignoré par la gate ; script `release.py` (B) pour le passage en `production` ; précisions sur la distribution de référence (PSI) ; repli d'export si WAL échoue ; piège de fuite dans le rejeu |
