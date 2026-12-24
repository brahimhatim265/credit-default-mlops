# Rapport de la gate qualité

**GATE RÉUSSIE** : le candidat peut être promu en `staging`.

- Run candidat : `916af86955dc42618f3754836930b6b3` (modèle `hist_gradient_boosting`)
- URI du modèle : `models:/m-50df3715916545b7865a8492658fdc4e`
- Date (UTC) : 2026-12-21T00:05:17+00:00 ; commit Git : `046c551`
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
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | 0.543406 | >= 0.528406 | passed | valeur mesurée 0.543406 ≥ seuil 0.528406 (production v4 : 0.543406 − tolérance 0.015000) |
| 2 | PR-AUC ≥ plancher absolu | 0.543406 | >= 0.380000 | passed | valeur mesurée 0.543406 ≥ seuil 0.380000 |
| 3 | Rappel ≥ minimum (positif = score ≥ accept_below) | 0.696482 | >= 0.680000 | passed | valeur mesurée 0.696482 ≥ seuil 0.680000 |
| 4 | Précision ≥ minimum (positif = score ≥ accept_below) | 0.401739 | >= 0.380000 | passed | valeur mesurée 0.401739 ≥ seuil 0.380000 |
| 5 | Tests de données et de modèle verts | 1.000000 | == 1.000000 | passed | `make test-data test-model` : code de sortie 0 |

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : 0.543406
- Brier : 0.136117
- Rappel au seuil : 0.696482
- Précision au seuil : 0.401739
- F1 au seuil : 0.509559

## Valeurs de `configs/gate.yaml`

- min_recall = 0.680000, min_precision = 0.380000, min_pr_auc = 0.380000, tolerance_pr_auc = 0.015000
