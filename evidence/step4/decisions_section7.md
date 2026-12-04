# Copie des lignes #15 et #17 et de la section 7 de decisions/decisions.md (état du 2026-12-04)

| 15 | Matrice de coûts et seuils | Seuils **déduits de la matrice de coûts** (voir section 7), pas fixés à la main. Stockés dans `configs/thresholds.yaml` (source unique, lue par l'API et par la gate). **Valeurs retenues le 2026-12-04 : `accept_below` = 0,18 et `reject_from` = 0,40**, dérivées des coûts de `configs/costs.yaml` (Ca = 100, Cr = 30, Cm = 18) par `python -m pipelines.thresholds --write`. Contrainte métier : l'examen manuel traite au plus 20 à 25 % des demandes ; cette capacité est la contrainte principale et les coûts en sont le reflet implicite (voir section 7). Calibration des seuils sur les prédictions out-of-fold du train, jamais sur le test. | A | Décidé | 2026-12-04 | Jeu B choisi parmi A (100/25/15), B (100/30/18) et C (100/40/20) : part d'examen 16,2 % (marge de 9 points sous 25 %), stable si `accept_below` baisse de 0,01 ou 0,02 (A dépasserait 25 %), dans la plage visée de 15 à 25 %. Coûts = hypothèses. Détail : `reports/threshold_report.md` |
| 17 | Quality gate | Promotion en `production` seulement si **toutes** les conditions sont vraies : (1) PR-AUC ≥ PR-AUC(production) − tolérance (la production de référence **ignore les versions `dummy=true`** : le modèle factice n'a pas de métriques ; s'il n'y a que lui, la condition 1 est sautée) ; (2) rappel ≥ X ; (3) précision ≥ Y ; (4) PR-AUC ≥ plancher absolu (le premier modèle n'a pas de production à laquelle se comparer) ; (5) tests de données et de modèle verts. Valeurs de X, Y, tolérance et planchers dans `configs/gate.yaml`. **Ordre de calcul** : calibration → seuils → X et Y (ils dépendent de la définition du positif). Les valeurs sont fixées à partir du modèle de référence, justifiées dans ce fichier, et **jamais ajustées uniquement pour passer la gate**. **Valeurs retenues le 2026-12-04** (`configs/gate.yaml`) : rappel ≥ 0,56 et précision ≥ 0,39 (positif = score ≥ 0,18), PR-AUC ≥ 0,36 (plancher absolu : à mi-chemin entre le hasard, 0,22, et la référence, 0,50), tolérance de PR-AUC 0,015. Règle écrite avant les chiffres (docstring de `pipelines/thresholds.py`) : référence moins 2 écarts-types de bruit (bruit de la référence + bruit d'une mesure sur 4 500 lignes, bootstrap, graine 42), arrondie vers le bas. En cas d'échec : non-promotion, rapport dans `reports/` indiquant la condition en échec, ligne dans ce journal. | A | Décidé | 2026-12-04 | Valeurs calculées par règle sur les prédictions out-of-fold ; le modèle de référence passe sa propre gate, un score aléatoire échoue. Détail : `reports/threshold_report.md` §6 |

## 7. Entrée à compléter : seuils issus de la matrice de coûts (#15)

**Notation** : Ca = coût d'un crédit accordé à tort · Cr = coût d'un bon client refusé à tort · Cm = coût d'un examen manuel (supposé fixe, l'examen levant le doute) · p = probabilité de défaut **calibrée**.

| Règle | Formule | Raisonnement |
|---|---|---|
| Refuser (sans examen) | p > Cr / (Ca + Cr) | on refuse quand p × Ca > (1 − p) × Cr |
| Accepter (avec examen) | p < Cm / Ca | on accepte quand p × Ca < Cm |
| Refuser (avec examen) | p > 1 − Cm / Cr | on refuse quand (1 − p) × Cr < Cm |
| Examiner | entre les deux seuils | |

La zone d'examen n'existe que si **Cm < Ca × Cr / (Ca + Cr)**. À vérifier avant de choisir les coûts.

**Exemple (illustratif, non retenu)** : Ca = 5, Cr = 1 → seuil sans examen ≈ 0,17 et condition Cm < 0,83. Avec Cm = 0,2 : accepter sous 0,04, refuser au-dessus de 0,80, examiner entre les deux. Ces seuils enverraient la majorité des demandes en examen, ce qui viole la contrainte « examen ≤ 20–25 % des demandes » : **les coûts doivent être ajustés (Cm plus élevé, ou Ca/Cr différents) jusqu'à respecter cette contrainte**, et la justification écrite ici. La capacité d'examen étant la contrainte principale, les coûts retenus en sont le reflet implicite ; le rapport le dit explicitement.

**À remplir**

| Hypothèse | Valeur retenue | Justification | Date |
|---|---|---|---|
| Ca | 100 | Unité de référence : perte d'un crédit accordé à tort (seuls les rapports comptent) | 2026-12-04 |
| Cr | 30 | Marge perdue sur un bon client refusé : environ 30 % de Ca, un défaut coûte donc environ 3,3 fois plus | 2026-12-04 |
| Cm | 18 | Temps d'analyste : 18 % de Ca ; condition Cm < 23,08 respectée | 2026-12-04 |
| Seuil `accept_below` | 0,18 | Cm / Ca | 2026-12-04 |
| Seuil `reject_from` | 0,40 | 1 − Cm / Cr | 2026-12-04 |
| Part d'examen manuel observée (CV train) | 16,2 % (accepté 68,9 %, refusé 14,9 %) | Sous la capacité de 25 % ; ±0,01 sur un seuil garde la part sous 25 % (pire cas de la grille ±0,02 : 20,7 %) | 2026-12-04 |
| Calibration vérifiée (Brier / courbe) | Brier 0,1402 ; écarts dans l'IC 95 % autour des deux seuils | Autour de `reject_from` les intervalles sont minces (54 à 147 clients) : calibration moins établie, voir `reports/threshold_report.md` §5 | 2026-12-04 |

**Limite connue (2026-12-04).** Les seuils (0,18 / 0,40) et les valeurs de la gate sont calculés avec le modèle de **référence** (régression logistique recalibrée par isotonique). Si le modèle final est HistGradientBoosting (étape 6), la **part d'examen et la calibration autour des seuils doivent être revérifiées** avec `make thresholds MODEL_TYPE=hist_gradient_boosting`, et la décision journalisée ici. Le rapport `reports/threshold_report.md` le dit aussi. Autre limite : autour de `reject_from` = 0,40 les intervalles de calibration comptent seulement 54 à 147 clients ; la calibration y est moins établie qu'autour de `accept_below`.

Les coûts sont des **hypothèses** : le rapport doit le dire, et indiquer que les seuils en découlent (`configs/thresholds.yaml`). Ces formules ne sont valables que si les probabilités sont calibrées (#14).

