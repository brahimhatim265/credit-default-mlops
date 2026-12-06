# Rapport de la gate qualité

**GATE RÉUSSIE** : le candidat peut être promu en `staging`.

- Run candidat : `f11d7a2e3cae4144b89d342b642dc668` (modèle `hist_gradient_boosting`)
- URI du modèle : `models:/m-f380acd27a884f6b85a2a905275bb794`
- Date (UTC) : 2026-12-06T11:05:39+00:00 ; commit Git : `5aba70a`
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
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | 0.543406 | >= — | skipped | condition SAUTÉE (ni réussie ni échouée) : la version 1 en production est le modèle factice (dummy=true, sans métriques) : ce n'est pas une référence |
| 2 | PR-AUC ≥ plancher absolu | 0.543406 | >= 0.360000 | passed | valeur mesurée 0.543406 ≥ seuil 0.360000 |
| 3 | Rappel ≥ minimum (positif = score ≥ accept_below) | 0.696482 | >= 0.560000 | passed | valeur mesurée 0.696482 ≥ seuil 0.560000 |
| 4 | Précision ≥ minimum (positif = score ≥ accept_below) | 0.401739 | >= 0.390000 | passed | valeur mesurée 0.401739 ≥ seuil 0.390000 |
| 5 | Tests de données et de modèle verts | 1.000000 | == 1.000000 | passed | `make test-data test-model` : code de sortie 0 |

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : 0.543406
- Brier : 0.136117
- Rappel au seuil : 0.696482
- Précision au seuil : 0.401739
- F1 au seuil : 0.509559

## Valeurs de `configs/gate.yaml`

- min_recall = 0.560000, min_precision = 0.390000, min_pr_auc = 0.360000, tolerance_pr_auc = 0.015000
