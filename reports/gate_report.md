# Rapport de la gate qualité

**GATE ÉCHOUÉE** : le candidat est **rejeté** et n'est pas enregistré dans le registre.

> Ce candidat est **volontairement dégradé** (démo : étiquettes d'entraînement mélangées). Son rejet est le résultat attendu.

- Run candidat : `63cd7d280c12465fb3c43303a7a45b3f` (modèle `logistic_regression`)
- URI du modèle : `models:/m-0c15a7454ac24c82aebb8da28cb5d56b`
- Date (UTC) : 2026-12-05T15:24:56+00:00 ; commit Git : `def048f`
- Jeu de test fixe (SHA256 des octets) : `6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce`
- Seuils de décision : accept_below = 0.180000, reject_from = 0.400000
- Positif pour rappel et précision : score ≥ accept_below

## Conditions en échec

- Condition 2 (PR-AUC ≥ plancher absolu) : valeur mesurée 0.212201, seuil >= 0.360000.
- Condition 4 (Précision ≥ minimum (positif = score ≥ accept_below)) : valeur mesurée 0.222397, seuil >= 0.390000.

## Conditions sautées (ni réussies, ni échouées)

- Condition 1 (PR-AUC ≥ PR-AUC de la production − tolérance) : condition SAUTÉE (ni réussie ni échouée) : la version 1 en production est le modèle factice (dummy=true, sans métriques) : ce n'est pas une référence.

## Les cinq conditions

| N° | Condition | Mesuré | Seuil | Statut | Détail |
|---|---|---|---|---|---|
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | 0.212201 | >= — | skipped | condition SAUTÉE (ni réussie ni échouée) : la version 1 en production est le modèle factice (dummy=true, sans métriques) : ce n'est pas une référence |
| 2 | PR-AUC ≥ plancher absolu | 0.212201 | >= 0.360000 | failed | valeur mesurée 0.212201 < seuil 0.360000 |
| 3 | Rappel ≥ minimum (positif = score ≥ accept_below) | 0.993970 | >= 0.560000 | passed | valeur mesurée 0.993970 ≥ seuil 0.560000 |
| 4 | Précision ≥ minimum (positif = score ≥ accept_below) | 0.222397 | >= 0.390000 | failed | valeur mesurée 0.222397 < seuil 0.390000 |
| 5 | Tests de données et de modèle verts | 1.000000 | == 1.000000 | passed | `make test-data test-model` : code de sortie 0 |

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : 0.212201
- Brier : 0.172538
- Rappel au seuil : 0.993970
- Précision au seuil : 0.222397
- F1 au seuil : 0.363469

## Valeurs de `configs/gate.yaml`

- min_recall = 0.560000, min_precision = 0.390000, min_pr_auc = 0.360000, tolerance_pr_auc = 0.015000
