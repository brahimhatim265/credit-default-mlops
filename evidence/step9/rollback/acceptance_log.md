# Journal d'acceptation des candidats (gate qualité)

Une ligne par candidat évalué par la gate (écrit par `scripts/promote.py`). Le journal de mise en production est `reports/release_log.md` (personne B).

| Date (UTC) | Type de modèle | Run | Statut | Version / alias | Condition(s) en échec | Réf. décision |
|---|---|---|---|---|---|---|
| 2026-12-05 15:18:32 | logistic_regression | 46b1fdd032b94c58b9644770dc2f6f0d | acceptée | v2 / staging | aucune ; condition(s) sautée(s) : 1 | démo |
| 2026-12-05 15:22:25 | logistic_regression (volontairement dégradé : étiquettes mélangées) | 63cd7d280c12465fb3c43303a7a45b3f | rejetée | — (non enregistrée) | 2. PR-AUC ≥ plancher absolu : 0.212201 (seuil >= 0.360000); 4. Précision ≥ minimum (positif = score ≥ accept_below) : 0.222397 (seuil >= 0.390000) | démo |
| 2026-12-06 11:16:21 | hist_gradient_boosting | f11d7a2e3cae4144b89d342b642dc668 | acceptée (verdict de la gate réutilisé) | v3 / staging (ancien staging : v2) | aucune ; condition(s) sautée(s) : 1 |  |
| 2026-12-06 11:25:29 | logistic_regression (volontairement dégradé : étiquettes mélangées) | 63cd7d280c12465fb3c43303a7a45b3f | rejetée (verdict de la gate réutilisé) | — (non enregistrée) | 2. PR-AUC ≥ plancher absolu : 0.212201 (seuil >= 0.360000); 4. Précision ≥ minimum (positif = score ≥ accept_below) : 0.222397 (seuil >= 0.390000) |  |
| 2026-12-06 21:54:14 | hist_gradient_boosting | 104543d692f64f38958c4a7f009de37a | acceptée (verdict de la gate réutilisé) | v4 / staging (ancien staging : v3) | aucune ; condition(s) sautée(s) : 1 |  |
| 2026-12-21 00:42:04 | hist_gradient_boosting | 2832f85fd8664fb19894ad35b6349737 | acceptée (verdict de la gate réutilisé) | v5 / staging (ancien staging : v4) | aucune |  |
| 2026-12-21 12:15:45 | hist_gradient_boosting | 5dcf6345920a41c58202d14c7ebd6566 | rejetée (verdict de la gate réutilisé) | — (non enregistrée) | 4. Précision ≥ minimum (positif = score ≥ accept_below) : 0.354186 (seuil >= 0.380000) | étape 9 : degraded |
