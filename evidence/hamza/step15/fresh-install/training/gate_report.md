# Rapport de la gate qualité

**GATE RÉUSSIE** : le candidat peut être promu en `staging`.

- Run candidat : `4a0c920787e54df39699785a2d4ac8f1` (modèle `hist_gradient_boosting`)
- URI du modèle : `models:/m-4a1b4bf2ae7b4326a8e7689d1263b597`
- Date (UTC) : 2027-01-01T22:34:50+00:00 ; commit Git : `ac02827`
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
