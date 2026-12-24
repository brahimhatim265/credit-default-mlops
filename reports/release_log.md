# Journal des mises en production

| Date UTC | Action | Ancienne version | Version candidate | Détails |
|---|---|---|---|---|
| 2026-12-08T02:01:26.890469+00:00 | REFUSED | - | - | INVALID_PARAMETER_VALUE: Registered model alias staging not found. |
| 2026-12-09T00:25:56.021132+00:00 | SUCCESS | 1 | 4 | Quality gate et smoke test validés, API rechargée |
| 2026-12-13T19:26:38.515786+00:00 | ROLLBACK_REFUSED | - | - | Test contrôlé : absence de version précédente : Aucune version précédente disponible (tag previous_production_version absent) |
| 2026-12-13T23:23:53.459556+00:00 | ROLLBACK_SUCCESS | 4 | 1 | Dégradation simulée des performances du modèle |
| 2026-12-13T23:42:50.035783+00:00 | SUCCESS | 1 | 4 | Quality gate et smoke test validés, API rechargée |
| 2026-12-21T11:44:15.951166+00:00 | SUCCESS | 4 | 5 | Quality gate et smoke test validés, API rechargée |
| 2026-12-24T01:07:21.238939+00:00 | ROLLBACK_SUCCESS | 5 | 4 | Dégradation confirmée par l'alerte ModelPerformanceDegraded (feedback simulé) |
