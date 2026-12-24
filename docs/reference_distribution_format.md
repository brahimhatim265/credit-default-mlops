# Format de `reference_distribution.json`

Document pour **Personne B** (lecteur du fichier, calcul du PSI de dérive `model_feature_drift`).
Contrat : `docs/contract_model.md` section 6. Producteur : `pipelines/reference.py`
(étape DVC `reference`). **À relire et valider par B avant la fusion.**

## Ce que contient le fichier

La distribution de chaque variable d'entrée **sur le jeu d'entraînement** (`train.csv`), sur les
valeurs **brutes** telles que l'API les reçoit (pas de `clean_education` : `EDUCATION = 0` compte dans
la case 0). Le fichier est **déterministe** : pas de date, pas d'identifiant de run ; deux exécutions
donnent exactement les mêmes octets.

```json
{
  "format_version": 1,
  "contract_version": "1.2",
  "source": "data/processed/train.csv",
  "n_rows": 21000,
  "features": {
    "LIMIT_BAL": {"type": "binned", "edges": [30000.0, 50000.0, "..."], "proportions": [0.126, "..."]},
    "PAY_1":     {"type": "categorical", "values": [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], "proportions": ["..."]}
  }
}
```

Les 21 variables sont dans l'ordre canonique du contrat (`LIMIT_BAL`, `AGE`, `EDUCATION`,
`PAY_1`…`PAY_6`, `BILL_AMT1`…`BILL_AMT6`, `PAY_AMT1`…`PAY_AMT6`). `ID` et `default` n'y sont pas.

## Deux types de variables

**`categorical`** (`PAY_1`…`PAY_6`, `EDUCATION`) : la « case » est la valeur elle-même.
`values` liste **toutes les valeurs légales de l'API** (`PAY_*` : −2 à 8 ; `EDUCATION` : 0 à 6), même
celles qui n'apparaissent pas dans le train : leur proportion vaut alors **0**. Ainsi toute valeur
légale reçue en production a une case. `proportions[i]` correspond à `values[i]`.

**`binned`** (les 14 autres variables) : `edges` contient les **bornes intérieures** (déciles 0,1 à 0,9
du train, arrondis à 6 décimales, **dédoublonnés**, strictement croissants). Avec *k* bornes il y a
*k + 1* cases, et `len(proportions) = len(edges) + 1`. Quand beaucoup de valeurs sont identiques
(zéros de `PAY_AMT*`), il reste moins de 10 cases : c'est normal.

### Convention des intervalles (à respecter à l'identique)

Cases **ouvertes aux extrémités** :

- case 0 : `x <= edges[0]` (de −∞ à la première borne, comprise) ;
- case *i* : `edges[i-1] < x <= edges[i]` ;
- dernière case : `x > edges[-1]` (jusqu'à +∞).

Une valeur hors de la plage du train tombe donc dans une case extrême. Avec numpy :

```python
import numpy as np
index = np.searchsorted(np.asarray(edges, dtype="float64"), x, side="left")   # binned
index = values.index(x)                                                          # categorical
```

`side="left"` est **obligatoire** (avec `"right"`, une valeur égale à une borne changerait de case).
`pipelines.reference.bin_index(spec, valeurs)` est l'implémentation de référence.

## Pas d'epsilon dans le fichier

Les proportions sont les proportions **brutes** (somme = 1 à 1e-9 près), certaines valent 0.
**B applique l'epsilon** pour éviter `log(0)`. Exemple **illustratif** de PSI (à adapter par B) :

```python
import numpy as np

def psi(reference_props, window_counts, eps=1e-4):
    ref = np.maximum(np.asarray(reference_props, dtype="float64"), eps)
    cur = np.asarray(window_counts, dtype="float64")
    cur = np.maximum(cur / cur.sum(), eps)
    return float(np.sum((cur - ref) * np.log(cur / ref)))

# spec = reference["features"]["LIMIT_BAL"]
# counts = np.bincount(np.searchsorted(spec["edges"], window_values, side="left"),
#                      minlength=len(spec["proportions"]))
# psi(spec["proportions"], counts)
```

La valeur de `eps` (ici 1e-4) et la taille de la fenêtre glissante sont choisies par B.

## Fichier de test pour B

`tests/fixtures/reference_distribution_sample.json` est le même format, calculé sur
`tests/fixtures/sample_credit.csv` (500 lignes). Il permet de développer et tester le PSI **sans MLflow
ni DVC**. Il est versionné dans Git et un test vérifie qu'il correspond toujours au code.

## Récupération depuis le registre

Le fichier est **dans le dossier de l'artefact du modèle, à côté de `MLmodel`**. L'enregistrement dans
le registre le copie, donc il suit la version et ses alias (`staging`, `production`). Téléchargement
(MLflow 3.18, testé dans un processus neuf, voir `tests/model/test_train_integration.py`) :

```python
import json
import mlflow, mlflow.artifacts

mlflow.set_tracking_uri("http://localhost:5000")
path = mlflow.artifacts.download_artifacts(
    artifact_uri="models:/credit_default_model@production/reference_distribution.json"
)
reference = json.load(open(path, encoding="utf-8"))
```

La forme `models:/credit_default_model/<version>/reference_distribution.json` marche aussi.
**Attention** : les versions enregistrées avant l'étape 6 (la version 1, factice, et la version 2,
régression logistique) **n'ont pas ce fichier** : le téléchargement échoue pour elles. Seules les
versions promues à partir de l'étape 6 l'ont. Comme le dossier du modèle est immuable après coup, le
fichier ne peut pas être « corrigé » dans une version existante : il faut un nouveau candidat.

## Candidats de l'étape 9 (feedback simulé)

Pour un candidat de scénario (`make retrain SCENARIO=<nom>`), `reference_distribution.json` est calculé sur
le **jeu de réentraînement** (train + feedback **simulé**, décision #63), pas sur le train seul. Le format
du fichier ne change pas. Les tags de la version (`scenario`, `simulated_feedback`, SHA256 du jeu) disent
d'où il vient.
