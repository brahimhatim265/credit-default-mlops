# Contrat d'API — Credit Default Model (v1.3)

> Fichier : `docs/contract_api.md`
> Remplace la partie « routes » du contrat d'interface unique de la v1.0. Le contrat du modèle est dans `docs/contract_model.md`.
> **Statut : contrat implémenté, soumis à validation croisée finale.** Toute modification = PR relue par l'autre + une ligne dans `decisions/decisions.md` + incrément de version.
> Propriétaire : **B** (service). Lecteur principal : **A** (journalisation, réentraînement).
> Références : décisions #6, #8, #9, #19–#24, #26–#27, #38.

---

## 1. Généralités

| Élément | Valeur |
|---|---|
| Format | JSON (UTF-8), en-tête `Content-Type: application/json` |
| Framework | FastAPI (validation d'entrée par schéma Pydantic, `extra = forbid`) |
| Port | 8000 |
| Horodatage | ISO 8601 UTC, avec `Z` (ex. `2026-12-01T10:00:00Z`) |
| Identifiant de requête | `request_id` : uuid4, **généré côté serveur** (décision #21) |
| Authentification | Aucune sur `/predict`, `/feedback`, `/health`, `/metrics` (périmètre local). `/admin/*` protégé par jeton (voir 3.4) |
| Objectif indicatif de latence | p95 < 200 ms sur `/predict` (à confirmer, sert de base au seuil d'alerte) |
| Configuration (variables d'environnement) | `MODEL_ALIAS` : alias chargé (défaut `production` ; `staging` pour l'instance du test de fumée, décision #24). `LOG_PREDICTIONS` : `true` par défaut ; `false` sur l'instance `staging`, pour ne pas écrire dans la vraie table `predictions`. `ADMIN_TOKEN` : jeton admin (voir 3.4). |

## 2. Schéma d'entrée : les 21 variables

Hypothèse de la décision #7 : `SEX` et `MARRIAGE` **ne sont jamais envoyées** à l'API. Tout champ inconnu (donc `SEX` ou `MARRIAGE` aussi) est rejeté en **422**.

L'API valide le **schéma brut** (décision #10) : elle accepte les valeurs `EDUCATION` 0, 5 et 6 du dataset UCI. Le remplacement par 4 (« autre ») est fait **dans le Pipeline du modèle** (voir `contract_model.md`), pas dans l'API. La valeur reçue est journalisée telle quelle.

| Champ | Type | Contrainte | Description |
|---|---|---|---|
| `LIMIT_BAL` | float | > 0 | Crédit accordé (dollars taïwanais) |
| `AGE` | int | 18 à 100 | Âge en années |
| `EDUCATION` | int | 0 à 6 (brut ; 1 à 4 documentés, 0/5/6 ramenés à 4 par le modèle) | 1 master/doctorat, 2 université, 3 lycée, 4 autre |
| `PAY_1` | int | -2 à 8 | Statut de remboursement, septembre (`PAY_0` dans le fichier UCI, renommée) |
| `PAY_2` … `PAY_6` | int | -2 à 8 | Statut de remboursement, août à avril |
| `BILL_AMT1` … `BILL_AMT6` | float | aucune borne minimale (**les valeurs négatives sont légitimes**) ; borne de sanité ±10⁷ | Montant de la facture, septembre à avril |
| `PAY_AMT1` … `PAY_AMT6` | float | ≥ 0 | Montant payé, septembre à avril |

Aucune valeur manquante n'est acceptée : champ absent ou `null` → 422.

Ordre canonique des colonnes (identique dans le contrat du modèle, la table `predictions` et les exports) :

```
LIMIT_BAL, AGE, EDUCATION,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

## 3. Routes

### 3.1 `GET /health`

Sert à la supervision et au test de fumée de la promotion (décision #24). `model_alias` permet de vérifier que l'instance de test a bien chargé `staging`.

**200**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_alias": "production",
  "model_name": "credit_default_model",
  "model_version": "4"
}
```

**503** (aucun modèle chargé)
```json
{
  "status": "unavailable",
  "model_loaded": false
}
```

### 3.2 `POST /predict`

**Requête** (les 21 champs sont obligatoires)
```json
{
  "LIMIT_BAL": 50000,
  "AGE": 35,
  "EDUCATION": 2,
  "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 12000, "BILL_AMT2": 11500, "BILL_AMT3": 11000,
  "BILL_AMT4": 10500, "BILL_AMT5": 10000, "BILL_AMT6": 9500,
  "PAY_AMT1": 1500, "PAY_AMT2": 1500, "PAY_AMT3": 1400,
  "PAY_AMT4": 1400, "PAY_AMT5": 1300, "PAY_AMT6": 1200
}
```

**200**
```json
{
  "request_id": "3f6c2b1e-8a47-4d0e-9b53-2f7d6c1a9e10",
  "default_probability": 0.37,
  "decision": "review",
  "model_name": "credit_default_model",
  "model_version": "4",
  "thresholds": {
    "accept_below": 0.18,
    "reject_from": 0.40
  }
}
```

| Champ de sortie | Type | Description |
|---|---|---|
| `request_id` | string (uuid4) | Clé de jointure avec `/feedback` |
| `default_probability` | float dans [0, 1] | `predict_proba(X)[:, 1]` du modèle (probabilité calibrée) |
| `decision` | `"accept"` \| `"review"` \| `"reject"` | Voir section 4 |
| `model_name`, `model_version` | string | Modèle réellement utilisé pour cette requête |
| `thresholds` | objet | Seuils en vigueur (lus dans `configs/thresholds.yaml`) |

**Effets de bord** : une ligne est écrite dans la table `predictions` (section 6) **avant** de répondre (sauf si `LOG_PREDICTIONS=false`, voir section 1 : instance de test de fumée). Si l'écriture échoue → 500 `internal_error` (pas de réponse sans trace, sinon le feedback serait inutilisable).

**Erreurs** : 422 `validation_error`, 503 `model_unavailable`, 500 `internal_error`.

### 3.3 `POST /feedback`

**Requête**
```json
{
  "request_id": "3f6c2b1e-8a47-4d0e-9b53-2f7d6c1a9e10",
  "true_label": 1,
  "timestamp": "2026-12-01T10:00:00Z"
}
```

| Champ | Type | Contrainte |
|---|---|---|
| `request_id` | string (uuid4) | obligatoire, doit exister dans `predictions` (vérifié avant l'insertion, pour renvoyer 404 et non une erreur d'intégrité 500) |
| `true_label` | int | obligatoire, 0 ou 1 (1 = défaut constaté) |
| `timestamp` | string ISO 8601 | optionnel, défaut = heure du serveur |

**201**
```json
{ "status": "stored" }
```

**Erreurs** : 404 `request_id_not_found`, 409 `feedback_already_received` (un seul feedback par `request_id`), 422 `validation_error`.

### 3.4 `POST /admin/reload`

Recharge le modèle `credit_default_model@<MODEL_ALIAS>` (par défaut `production`) depuis le registre (décisions #19, #20, #24). Utilisé après une promotion **et** après un rollback.

**En-tête obligatoire** : `X-Admin-Token: <jeton>`. Le jeton vient de la variable d'environnement `ADMIN_TOKEN` (fichier `.env`, jamais dans Git). Si `ADMIN_TOKEN` est absent ou vide, **toutes** les requêtes `/admin/*` sont refusées (401) : un en-tête vide ne doit jamais passer. Comparaison en temps constant (`hmac.compare_digest`).

**200**
```json
{
  "status": "reloaded",
  "previous_version": "2",
  "model_version": "4"
}
```

**Règle de sûreté** : le rechargement est **atomique**. Si le chargement du nouveau modèle échoue (alias absent, artefact illisible, signature incompatible), l'API **garde l'ancien modèle en service** et répond 500 `reload_failed`.

**Erreurs** : 401 `unauthorized` (jeton absent ou invalide), 500 `reload_failed`.

> Les versions de modèle présentées dans les exemples sont
> indicatives. La version réellement utilisée dépend du registre
> MLflow local et de l'alias `production`.

### 3.5 `GET /metrics`

Format texte Prometheus. Contenu défini en section 7.

## 4. Règle de décision

Seuils lus dans `configs/thresholds.yaml` (source unique, lue par l'API **et** par la gate de A).

```
p < accept_below                    -> "accept"
accept_below <= p < reject_from     -> "review"
p >= reject_from                    -> "reject"
```

Valeurs retenues : `accept_below = 0.18` et `reject_from = 0.40`,déterminées à partir de la matrice de coûts (décision #15, section 7 du journal).
Le fichier de configuration doit vérifier `0 < accept_below < reject_from < 1` au chargement, sinon l'API refuse de démarrer.

## 5. Format d'erreur et codes HTTP

Toutes les erreurs ont la même forme :

```json
{
  "error": {
    "code": "validation_error",
    "message": "Invalid input",
    "details": [ { "field": "AGE", "problem": "must be between 18 and 100" } ]
  }
}
```

`details` n'existe que pour `validation_error`.

FastAPI renvoie par défaut les 422 sous la forme `{"detail": [...]}` : un gestionnaire d'exception personnalisé (`RequestValidationError`) convertit cette réponse dans le format ci-dessus.

| HTTP | `code` | Cas |
|---|---|---|
| 401 | `unauthorized` | Jeton admin absent, invalide ou non configuré |
| 404 | `request_id_not_found` | `/feedback` avec un `request_id` inconnu |
| 409 | `feedback_already_received` | Second feedback pour le même `request_id` |
| 422 | `validation_error` | Champ manquant, `null`, type faux, hors plage, **champ inconnu** (ex. `SEX`) |
| 500 | `internal_error` / `reload_failed` | Erreur interne, échec d'écriture en base, échec de rechargement |
| 503 | `model_unavailable` | Aucun modèle chargé |

## 6. Journalisation : schéma SQLite

La base `serving.db` utilise SQLite en mode WAL, avec les clés étrangères activées et un seul worker API.

Le test de concurrence a validé 200 prédictions, 200 feedbacks et 200 enregistrements joints.

Conformément à la décision #42, le pipeline de réentraînement n'ouvre pas directement la base SQLite depuis WSL Il utilise un export CSV produit en lecture seule depuis le conteneur correspondant.

L'export contient exactement 25 colonnes, dont les 21 features, le label réel, la version du modèle, le request_id et l'horodatage du feedback.

Les instances de simulation disposent de bases distinctes de celle de production.

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS predictions (
  request_id          TEXT PRIMARY KEY,           -- uuid4
  timestamp           TEXT NOT NULL,              -- ISO 8601 UTC
  LIMIT_BAL           REAL    NOT NULL,
  AGE                 INTEGER NOT NULL,
  EDUCATION           INTEGER NOT NULL,           -- valeur brute reçue
  PAY_1 INTEGER NOT NULL, PAY_2 INTEGER NOT NULL, PAY_3 INTEGER NOT NULL,
  PAY_4 INTEGER NOT NULL, PAY_5 INTEGER NOT NULL, PAY_6 INTEGER NOT NULL,
  BILL_AMT1 REAL NOT NULL, BILL_AMT2 REAL NOT NULL, BILL_AMT3 REAL NOT NULL,
  BILL_AMT4 REAL NOT NULL, BILL_AMT5 REAL NOT NULL, BILL_AMT6 REAL NOT NULL,
  PAY_AMT1  REAL NOT NULL, PAY_AMT2  REAL NOT NULL, PAY_AMT3  REAL NOT NULL,
  PAY_AMT4  REAL NOT NULL, PAY_AMT5  REAL NOT NULL, PAY_AMT6  REAL NOT NULL,
  default_probability REAL    NOT NULL CHECK (default_probability BETWEEN 0 AND 1),
  decision            TEXT    NOT NULL CHECK (decision IN ('accept','review','reject')),
  model_version       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
  request_id  TEXT PRIMARY KEY REFERENCES predictions(request_id),
  true_label  INTEGER NOT NULL CHECK (true_label IN (0,1)),
  timestamp   TEXT NOT NULL
);
```

Règles :
- `SEX` et `MARRIAGE` ne figurent **jamais** dans ces tables (décision #38).
- Un seul feedback par `request_id` (clé primaire) → 409 au second.
- La base est créée par un script unique `serving/init_db.sql`, qui sert aussi de référence à A. Un test (`tests/api/`) vérifie que la base réelle correspond à ce schéma.
- `PRAGMA foreign_keys = ON` se pose à **chaque connexion** (le mode WAL, lui, est persistant). Prévoir un `busy_timeout` et un seul worker uvicorn.

## 7. Métriques Prometheus (`GET /metrics`)

| Nom | Type | Labels | Rôle |
|---|---|---|---|
| `api_requests_total` | counter | `route`, `status` | Volume et taux d'erreur |
| `api_request_latency_seconds` | histogram | `route` | Latence |
| `api_errors_total` | counter | `route`, `error_type` | Erreurs par type |
| `model_score` | histogram | `model_version` | Distribution des scores |
| `model_decisions_total` | counter | `decision`, `model_version` | Part d'examen manuel, de refus |
| `model_feature_drift` | gauge | `feature` | PSI de la feature par rapport à la distribution de référence, sur une fenêtre glissante (voir ci-dessous) |
| `feedback_received_total` | counter | `label` | Volume de feedback |
| `model_info` | gauge | `model_version` | Valeur 1 pour la version en service |
| `model_feedback_count` | gauge | `model_version` | Nombre de feedbacks joints à une prédiction de cette version |
| `model_recall_feedback` | gauge | `model_version` | Rappel mesuré sur les feedbacks (positif = score ≥ `accept_below`) |
| `model_brier_feedback` | gauge | `model_version` | Score de Brier mesuré sur les feedbacks |
| `model_feedback_positive_count` | gauge | `model_version` | Nombre de labels réels positifs |
| `model_feedback_metrics_available` | gauge | Aucun | Disponibilité des métriques de performance |
| `model_drift_sample_count` | gauge | Aucun | Nombre de prédictions dans la fenêtre PSI |
| `model_drift_reference_available` | gauge | Aucun | Disponibilité de la distribution de référence |
| `model_drift_metrics_available` | gauge | Aucun | Disponibilité des valeurs de PSI |
| `model_drift_reference_fixture` | gauge | Aucun | Indicateur d'utilisation d'une référence de test |

Les métriques de performance sont calculées à partir de la jointure entre prédictions et feedbacks. Leur disponibilité est exposée explicitement.

Le monitoring du feedback est activé par `MONITORING_FEEDBACK_ENABLED=true` sur les instances de simulation. Il reste désactivé par défaut en production.

Les alertes et les autorisations de rollback utilisent des règles distinctes et des conditions supplémentaires, décrites dans `docs/runbook.md`.

`model_feature_drift` compare la distribution reçue à `reference_distribution.json`, produit par A avec chaque version du modèle (voir `contract_model.md`, section 6). Le PSI est calculé sur les **N dernières requêtes** (valeur de N dans le runbook, par exemple 500) et n'est publié qu'au-delà d'un nombre minimal d'échantillons ; en dessous, la métrique n'est pas mise à jour.

## 8. Tests de contrat attendus (`tests/api/`)

- `/health` : 200 avec modèle, 503 sans modèle.
- `/predict` : 200 nominal ; 422 pour chacun des cas : champ manquant, `null`, type faux, hors plage, champ inconnu (`SEX`) ; `decision` cohérente avec les seuils (valeurs limites : `p = accept_below`, `p = reject_from`) ; `request_id` unique à chaque appel ; ligne présente dans `predictions` après l'appel.
- `/feedback` : 201 nominal ; 404 id inconnu ; 409 doublon ; 422 `true_label` ≠ 0/1.
- `/admin/reload` : 401 sans jeton ; 200 avec jeton ; l'ancien modèle reste en service si le chargement échoue ; 401 aussi si `ADMIN_TOKEN` est absent ou vide.
- Instance `MODEL_ALIAS=staging` avec `LOG_PREDICTIONS=false` : `/health` indique l'alias chargé ; `/predict` répond sans écrire dans `predictions`.
- Les erreurs 422 respectent le format de la section 5 (et non le `{"detail": [...]}` par défaut de FastAPI).
- Schéma SQLite réel = schéma de la section 6.
- Les réponses respectent les formats des sections 3 et 5.

## 9. Historique

| Version | Changements |
|---|---|
| v1.0 | Contrat d'interface unique (19 features) |
| v1.1 | Contrat scindé (API / modèle) ; 21 features (`AGE`, `EDUCATION` ajoutées) ; `/admin/reload` avec jeton et rechargement atomique ; format d'erreur unique ; schéma SQL complet ; métriques de performance par feedback pour la règle de rollback |
| v1.2 | `MODEL_ALIAS` et `LOG_PREDICTIONS` (instance de test de fumée) ; `model_alias` dans `/health` ; jeton admin refusé s'il n'est pas configuré ; format d'erreur 422 forcé ; vérification du `request_id` avant insertion ; point de vigilance WAL et solution de repli ; règles SQLite (clés étrangères par connexion, `busy_timeout`) ; fenêtre glissante pour le PSI ; tests associés |
| v1.3 | Validation du comportement WAL ; export CSV harmonisé utilisant l'horodatage du feedback ; métriques de disponibilité, de drift et de feedback ; isolation des simulations ; clarification des règles opérationnelles et des seuils définitifs |
