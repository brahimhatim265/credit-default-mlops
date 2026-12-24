# Rapport de la gate qualité

**GATE ÉCHOUÉE** : le candidat est **rejeté** et n'est pas enregistré dans le registre.

- Run candidat : `5dcf6345920a41c58202d14c7ebd6566` (modèle `hist_gradient_boosting`)
- URI du modèle : `models:/m-f61c9b9229f24e30bafd78ecaa2fc1c2`
- Date (UTC) : 2026-12-21T12:15:44+00:00 ; commit Git : `1111ef7`
- Jeu de test fixe (SHA256 des octets) : `6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce`
- Seuils de décision : accept_below = 0.180000, reject_from = 0.400000
- Positif pour rappel et précision : score ≥ accept_below

## Conditions en échec

- Condition 4 (Précision ≥ minimum (positif = score ≥ accept_below)) : valeur mesurée 0.354186, seuil >= 0.380000.

## Conditions sautées (ni réussies, ni échouées)

- Aucune.

## Les cinq conditions

| N° | Condition | Mesuré | Seuil | Statut | Détail |
|---|---|---|---|---|---|
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | 0.543320 | >= 0.533925 | passed | valeur mesurée 0.543320 ≥ seuil 0.533925 (production v5 : 0.548925 − tolérance 0.015000) |
| 2 | PR-AUC ≥ plancher absolu | 0.543320 | >= 0.380000 | passed | valeur mesurée 0.543320 ≥ seuil 0.380000 |
| 3 | Rappel ≥ minimum (positif = score ≥ accept_below) | 0.773869 | >= 0.680000 | passed | valeur mesurée 0.773869 ≥ seuil 0.680000 |
| 4 | Précision ≥ minimum (positif = score ≥ accept_below) | 0.354186 | >= 0.380000 | failed | valeur mesurée 0.354186 < seuil 0.380000 |
| 5 | Tests de données et de modèle verts | 1.000000 | == 1.000000 | passed | `make test-data test-model` : code de sortie 0 |

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : 0.543320
- Brier : 0.136927
- Rappel au seuil : 0.773869
- Précision au seuil : 0.354186
- F1 au seuil : 0.485958

## Valeurs de `configs/gate.yaml`

- min_recall = 0.680000, min_precision = 0.380000, min_pr_auc = 0.380000, tolerance_pr_auc = 0.015000
