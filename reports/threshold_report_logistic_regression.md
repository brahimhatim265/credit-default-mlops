# Rapport de l'étape 4 : seuils de décision et valeurs de la gate

Modèle de référence : **logistic_regression** + isotonique. Toutes les valeurs sont calculées sur les
prédictions **out-of-fold du jeu d'entraînement** (21000 lignes, taux de défaut 22,1 %).
Le jeu de test fixe n'est jamais lu. Régénéré par `python -m pipelines.thresholds`.

## 1. Avertissements

- **Les coûts sont des hypothèses de travail**, pas des mesures. Seuls leurs rapports comptent.
- Ces chiffres décrivent le modèle de référence sur le jeu d'entraînement ; ils ne promettent rien
  sur des clients futurs. Les seuils devront être revérifiés si le modèle change (étape 6).
- La capacité d'examen de 25,0 % est une contrainte posée, pas un fait mesuré.

## 2. Coûts retenus et seuils dérivés

| Coût | Valeur | Sens |
|---|---|---|
| Ca | 100 | accepter un client qui fait défaut |
| Cr | 30 | refuser un bon client |
| Cm | 18 | un examen manuel |

- `accept_below` = Cm / Ca = **0,18** ; `reject_from` = 1 − Cm / Cr = **0,40**.
- Condition de la zone d'examen : Cm < Ca·Cr/(Ca+Cr) = 23,08 : **respectée**.

Justification (extraite de `configs/costs.yaml`) :

> Matrice de coûts de la politique à trois zones (étape 4, décision #15).
> HYPOTHÈSES de travail, pas des mesures : on ne connaît pas les vrais coûts d'une banque.
> Seuls les RAPPORTS comptent (Ca = 100 sert d'unité de référence).
> ca : coût d'accepter un client qui fait défaut (perte sur le crédit)
> cr : coût de refuser un bon client (marge perdue)
> cm : coût d'un examen manuel (temps d'un analyste)
> Choix : jeu B (validé le 2026-12-04), parmi trois jeux comparés (A: 100/25/15, B: 100/30/18, C: 100/40/20).
> Justification : un défaut coûte environ 3,3 fois plus qu'un bon client perdu (cr = 30 % de ca) ;
> un examen coûte 18 % d'un défaut ; condition de la zone d'examen : cm < ca*cr/(ca+cr) = 23,08.
> Pourquoi B : part d'examen hors-échantillon d'environ 16 %, soit 9 points de marge sous la capacité de 25 % ;
> stable si accept_below baisse de 0,01 ou 0,02 (A dépasserait 25 %) ; reste dans la plage visée de 15 à 25 %.
> Les seuils de configs/thresholds.yaml sont DÉRIVÉS de ces trois nombres par pipelines/thresholds.py (--write).

## 3. Répartition des trois zones (out-of-fold)

| Zone | Clients | Part | Taux de défaut observé |
|---|---|---|---|
| Accepté (p < 0,18) | 14466 | 68,9 % | 12,9 % |
| Examen manuel | 3409 | 16,2 % | 24,4 % |
| Refusé (p ≥ 0,40) | 3125 | 14,9 % | 62,1 % |

- Part d'examen : **16,2 %** (capacité 25,0 %) : respectée ;
  dans la plage visée de 15,0 % à 25,0 %.
- Score maximum du modèle : 0,945 ; part des clients ≥ 0,50 : 12,2 % ; ≥ 0,80 : 0,3 %.
  Au total 3125 clients sont refusés, mais la densité locale autour de `reject_from` = 0,40 est faible :
  617 clients seulement dans [0,34, 0,46) (2,9 %),
  contre 13321 autour de `accept_below` (section 5).
- Classe positive (non acceptée automatiquement, p ≥ 0,18) : rappel **0,597**, précision **0,425**, F1 0,496.
- Coût moyen par demande : politique à trois zones **13,52** contre **13,99** pour la meilleure
  politique sans examen (refuser si p > Cr/(Ca+Cr)) : 3,4 % d'économie, sous les hypothèses de coûts.

![Distribution](threshold_score_distribution_logistic_regression.png)

## 4. Sensibilité de la part d'examen aux seuils

| accept_below \ reject_from | -0.02 | -0.01 | +0.00 | +0.01 | +0.02 |
|---|---|---|---|---|---|
| -0.02 | 19,9 % | 20,1 % | 20,3 % | 20,6 % | 20,7 % |
| -0.01 | 18,1 % | 18,3 % | 18,5 % | 18,7 % | 18,8 % |
| +0.00 | 15,8 % | 16,0 % | 16,2 % | 16,5 % | 16,6 % |
| +0.01 | 13,7 % | 13,9 % | 14,1 % | 14,4 % | 14,5 % |
| +0.02 | 11,6 % | 11,9 % | 12,1 % | 12,3 % | 12,4 % |

- Pire cas de la grille : 20,7 %. Un décalage de ±0,01 sur un seul seuil garde la part d'examen sous 25,0 %.
- Attention aux **paliers** : une calibration isotonique met beaucoup de clients sur quelques valeurs identiques ;
  un seuil juste en dessous d'un palier fait exploser la part d'examen (voir la figure).

![Sensibilité](threshold_review_share_logistic_regression.png)

## 5. Calibration autour des seuils

Intervalles de largeur 0.02, seuil au bord d'un intervalle. Un intervalle de moins de 100 clients est marqué non fiable.
Intervalles non fiables au total : 3, (accept_below : 0, reject_from : 3) : plus l'intervalle est mince, moins la calibration y est établie.
Intervalles dont l'écart dépasse l'IC 95 % : 0.

**Autour de accept_below = 0,18**

| Intervalle | n | Prédit | Observé | Écart | ± IC 95 % | Fiable (n ≥ 100) |
|---|---|---|---|---|---|---|
| [0.12, 0.14) | 9374 | 0,132 | 0,128 | -0.003 | 0,007 | oui |
| [0.14, 0.16) | 1150 | 0,150 | 0,149 | -0.001 | 0,021 | oui |
| [0.16, 0.18) | 862 | 0,170 | 0,181 | +0.011 | 0,026 | oui |
| [0.18, 0.20) | 871 | 0,190 | 0,184 | -0.006 | 0,026 | oui |
| [0.20, 0.22) | 572 | 0,209 | 0,231 | +0.022 | 0,035 | oui |
| [0.22, 0.24) | 492 | 0,230 | 0,215 | -0.014 | 0,036 | oui |

**Autour de reject_from = 0,40**

| Intervalle | n | Prédit | Observé | Écart | ± IC 95 % | Fiable (n ≥ 100) |
|---|---|---|---|---|---|---|
| [0.34, 0.36) | 147 | 0,349 | 0,415 | +0.066 | 0,080 | oui |
| [0.36, 0.38) | 54 | 0,369 | 0,333 | -0.036 | 0,126 | NON |
| [0.38, 0.40) | 92 | 0,390 | 0,457 | +0.067 | 0,102 | NON |
| [0.40, 0.42) | 73 | 0,408 | 0,356 | -0.052 | 0,110 | NON |
| [0.42, 0.44) | 145 | 0,428 | 0,441 | +0.014 | 0,081 | oui |
| [0.44, 0.46) | 106 | 0,449 | 0,358 | -0.091 | 0,091 | oui |

Brier out-of-fold global : 0,1402. Courbe de calibration de l'étape 3 : `calibration_curve.png`.

![Calibration](threshold_calibration_logistic_regression.png)

## 6. Valeurs de la gate

Règle écrite avant les chiffres (voir la docstring de `pipelines/thresholds.py`) : marge = 2 écarts-types de bruit
(bruit de la référence + bruit d'une mesure sur environ 4500 lignes), arrondie vers le bas.

| Métrique | Valeur de référence | Bruit référence (σ) | Bruit test (σ) | Contrôle bootstrap 4500 lignes | Valeur retenue |
|---|---|---|---|---|---|
| Rappel (p ≥ 0,18) | 0,597 | 0,0073 | 0,0155 | 0,0155 | `min_recall` = **0.56** |
| Précision (p ≥ 0,18) | 0,425 | 0,0060 | 0,0132 | 0,0132 | `min_precision` = **0.39** |
| PR-AUC | 0,502 | 0,0081 | 0,0173 | 0,0173 | `min_pr_auc` = **0.36** ; `tolerance_pr_auc` = **0.015** |

- Niveau du hasard pour la PR-AUC : 0,221 (taux de défaut). `min_pr_auc` est à mi-chemin entre le hasard et la référence.
- Le modèle de référence passe sa propre gate : rappel oui, précision oui, PR-AUC oui.
- Un score aléatoire échoue : rappel 0,818, précision 0,221 (min 0.39), PR-AUC 0,218 (min 0.36).

## 7. Limites

- Les coûts sont supposés ; changer leurs rapports change les seuils et les zones.
- Valeurs hors-échantillon sur le jeu d'entraînement ; le jeu de test fixe sert une seule fois par candidat, à l'étape 5.
- Les valeurs de la gate sont fixées pour la logistique recalibrée ; elles ne doivent pas être relâchées pour laisser passer un candidat.
