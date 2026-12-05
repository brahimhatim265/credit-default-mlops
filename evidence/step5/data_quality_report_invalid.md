# Rapport de qualité des données : fichier REFUSÉ

- Date (UTC) : 2026-12-05T15:17:45+00:00
- Fichier analysé : `tests/fixtures/invalid_credit.csv`
- Résultat : **validation échouée, le pipeline s'arrête avant tout entraînement**.
- Aucun fichier de `data/processed/` ni de `data/audit/` n'a été écrit.

## Problèmes détectés (champ, contrôle en échec, lignes fautives)

Les numéros de ligne sont les index des lignes de données (0 = première ligne après l'en-tête).

```
Raw schema validation failed:
  - column AGE: check 'in_range(18, 100)' failed on 1 row(s) (first row indexes: [1]); example values: -5
  - column PAY_3: check 'in_range(-2, 8)' failed on 1 row(s) (first row indexes: [2]); example values: 12
```
