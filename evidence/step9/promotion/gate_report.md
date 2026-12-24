# Rapport de la gate qualité

**GATE RÉUSSIE** : le candidat peut être promu en `staging`.

- Run candidat : `2832f85fd8664fb19894ad35b6349737` (modèle `hist_gradient_boosting`)
- URI du modèle : `models:/m-8003fbea8063401ab56bd504cbc0e783`
- Date (UTC) : 2026-12-21T00:41:45+00:00 ; commit Git : `1111ef7`
- Jeu de test fixe (SHA256 des octets) : `6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce`
- Seuils de décision : accept_below = 0.180000, reject_from = 0.400000
- Positif pour rappel et précision : score ≥ accept_below

## Conditions en échec

- Aucune condition en échec.

## Conditions sautées (ni réussies, ni échouées)

- Aucune.

## Les cinq conditions

| N° | Condition | Mesuré | Seuil | Statut | Détail |
|---|---|---|---|---|---|
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | 0.548925 | >= 0.528406 | passed | valeur mesurée 0.548925 ≥ seuil 0.528406 (production v4 : 0.543406 − tolérance 0.015000) |
| 2 | PR-AUC ≥ plancher absolu | 0.548925 | >= 0.380000 | passed | valeur mesurée 0.548925 ≥ seuil 0.380000 |
| 3 | Rappel ≥ minimum (positif = score ≥ accept_below) | 0.688442 | >= 0.680000 | passed | valeur mesurée 0.688442 ≥ seuil 0.680000 |
| 4 | Précision ≥ minimum (positif = score ≥ accept_below) | 0.402704 | >= 0.380000 | passed | valeur mesurée 0.402704 ≥ seuil 0.380000 |
| 5 | Tests de données et de modèle verts | 1.000000 | == 1.000000 | passed | `make test-data test-model` : code de sortie 0 |

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : 0.548925
- Brier : 0.135642
- Rappel au seuil : 0.688442
- Précision au seuil : 0.402704
- F1 au seuil : 0.508160

## Valeurs de `configs/gate.yaml`

- min_recall = 0.680000, min_precision = 0.380000, min_pr_auc = 0.380000, tolerance_pr_auc = 0.015000
