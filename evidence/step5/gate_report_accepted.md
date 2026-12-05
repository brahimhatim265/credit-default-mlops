# Rapport de la gate qualité

**GATE RÉUSSIE** : le candidat peut être promu en `staging`.

- Run candidat : `46b1fdd032b94c58b9644770dc2f6f0d` (modèle `logistic_regression`)
- URI du modèle : `models:/m-957d5a320fc347d6a9f31e5c0fac6816`
- Date (UTC) : 2026-12-05T15:20:26+00:00 ; commit Git : `def048f`
- Jeu de test fixe (SHA256 des octets) : `6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce`
- Seuils de décision : accept_below = 0.180000, reject_from = 0.400000
- Positif pour rappel et précision : score ≥ accept_below

## Conditions en échec

- Aucune condition en échec.

## Conditions sautées (ni réussies, ni échouées)

- Condition 1 (PR-AUC ≥ PR-AUC de la production − tolérance) : condition SAUTÉE (ni réussie ni échouée) : la version 1 en production est le modèle factice (dummy=true, sans métriques) : ce n'est pas une référence.

## Les cinq conditions

| N° | Condition | Mesuré | Seuil | Statut | Détail |
|---|---|---|---|---|---|
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | 0.496407 | >= — | skipped | condition SAUTÉE (ni réussie ni échouée) : la version 1 en production est le modèle factice (dummy=true, sans métriques) : ce n'est pas une référence |
| 2 | PR-AUC ≥ plancher absolu | 0.496407 | >= 0.360000 | passed | valeur mesurée 0.496407 ≥ seuil 0.360000 |
| 3 | Rappel ≥ minimum (positif = score ≥ accept_below) | 0.595980 | >= 0.560000 | passed | valeur mesurée 0.595980 ≥ seuil 0.560000 |
| 4 | Précision ≥ minimum (positif = score ≥ accept_below) | 0.402580 | >= 0.390000 | passed | valeur mesurée 0.402580 ≥ seuil 0.390000 |
| 5 | Tests de données et de modèle verts | 1.000000 | == 1.000000 | passed | `make test-data test-model` : code de sortie 0 |

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : 0.496407
- Brier : 0.142261
- Rappel au seuil : 0.595980
- Précision au seuil : 0.402580
- F1 au seuil : 0.480551

## Valeurs de `configs/gate.yaml`

- min_recall = 0.560000, min_precision = 0.390000, min_pr_auc = 0.360000, tolerance_pr_auc = 0.015000
