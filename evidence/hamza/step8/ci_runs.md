# Étape 8 — Preuves GitHub Actions

## Exécution nominale

- Workflow : CI - Credit Default MLOps
- Branche : feat/github-actions-ci
- URL : https://github.com/brahimhatim265/credit-default-mlops/actions/runs/48445709673
- Commit : 6070b2d

| Job | Résultat |
|---|---|
| Lint | PASS |
| Data and Model Tests | PASS |
| API Tests | PASS |
| Docker Build | PASS |

## Échec contrôlé

- URL : https://github.com/brahimhatim265/credit-default-mlops/actions/runs/48584083892
- Cause : violation volontaire des règles Ruff.
- Résultat : échec du job Lint.
- Décision : correction obligatoire avant fusion.

## Correction

- URL : https://github.com/brahimhatim265/credit-default-mlops/actions/runs/48587948718
- Action : suppression du fichier temporaire de démonstration.
- Résultat : les quatre jobs réussissent.

## Protection de main

- Statut : activée
- Contrôles requis : Lint, Data and Model Tests,
  API Tests, Docker Build.