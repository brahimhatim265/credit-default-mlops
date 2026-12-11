# Rapport de l'étape 4 : seuils de décision et valeurs de la gate

Modèle de référence : **hist_gradient_boosting**. Toutes les valeurs sont calculées sur les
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
| Accepté (p < 0,18) | 12817 | 61,0 % | 10,3 % |
| Examen manuel | 4991 | 23,8 % | 25,9 % |
| Refusé (p ≥ 0,40) | 3192 | 15,2 % | 63,5 % |

- Part d'examen : **23,8 %** (capacité 25,0 %) : respectée ;
  dans la plage visée de 15,0 % à 25,0 %.
- Score maximum du modèle : 0,884 ; part des clients ≥ 0,50 : 11,8 % ; ≥ 0,80 : 0,2 %.
  Au total 3192 clients sont refusés, mais la densité locale autour de `reject_from` = 0,40 est faible :
  1127 clients seulement dans [0,34, 0,46) (5,4 %),
  contre 7237 autour de `accept_below` (section 5).
- Classe positive (non acceptée automatiquement, p ≥ 0,18) : rappel **0,715**, précision **0,406**, F1 0,518.
- Coût moyen par demande : politique à trois zones **12,24** contre **12,85** pour la meilleure
  politique sans examen (refuser si p > Cr/(Ca+Cr)) : 4,7 % d'économie, sous les hypothèses de coûts.

![Distribution](threshold_score_distribution.png)

## 4. Sensibilité de la part d'examen aux seuils

| accept_below \ reject_from | -0.02 | -0.01 | +0.00 | +0.01 | +0.02 |
|---|---|---|---|---|---|
| -0.02 | 28,6 % | 29,1 % | 29,5 % | 30,0 % | 30,4 % |
| -0.01 | 25,5 % | 26,0 % | 26,4 % | 26,9 % | 27,2 % |
| +0.00 | 22,8 % | 23,3 % | 23,8 % | 24,3 % | 24,6 % |
| +0.01 | 20,2 % | 20,7 % | 21,1 % | 21,6 % | 21,9 % |
| +0.02 | 18,0 % | 18,5 % | 19,0 % | 19,5 % | 19,8 % |

- Pire cas de la grille : 30,4 %. Un décalage de ±0,01 sur un seul seuil NE garde PAS la part d'examen sous 25,0 %.
- Attention aux **paliers** : une calibration isotonique met beaucoup de clients sur quelques valeurs identiques ;
  un seuil juste en dessous d'un palier fait exploser la part d'examen (voir la figure).

![Sensibilité](threshold_review_share.png)

## 5. Calibration autour des seuils

Intervalles de largeur 0.02, seuil au bord d'un intervalle. Un intervalle de moins de 100 clients est marqué non fiable.
Intervalles non fiables au total : 0, 
Intervalles dont l'écart dépasse l'IC 95 % : 0.

**Autour de accept_below = 0,18**

| Intervalle | n | Prédit | Observé | Écart | ± IC 95 % | Fiable (n ≥ 100) |
|---|---|---|---|---|---|---|
| [0.12, 0.14) | 1869 | 0,130 | 0,123 | -0.007 | 0,015 | oui |
| [0.14, 0.16) | 1706 | 0,149 | 0,162 | +0.013 | 0,018 | oui |
| [0.16, 0.18) | 1213 | 0,169 | 0,165 | -0.005 | 0,021 | oui |
| [0.18, 0.20) | 1007 | 0,190 | 0,198 | +0.008 | 0,025 | oui |
| [0.20, 0.22) | 813 | 0,210 | 0,189 | -0.020 | 0,027 | oui |
| [0.22, 0.24) | 629 | 0,229 | 0,218 | -0.011 | 0,032 | oui |

**Autour de reject_from = 0,40**

| Intervalle | n | Prédit | Observé | Écart | ± IC 95 % | Fiable (n ≥ 100) |
|---|---|---|---|---|---|---|
| [0.34, 0.36) | 256 | 0,350 | 0,348 | -0.003 | 0,058 | oui |
| [0.36, 0.38) | 198 | 0,370 | 0,394 | +0.024 | 0,068 | oui |
| [0.38, 0.40) | 195 | 0,389 | 0,374 | -0.015 | 0,068 | oui |
| [0.40, 0.42) | 171 | 0,409 | 0,433 | +0.024 | 0,074 | oui |
| [0.42, 0.44) | 152 | 0,430 | 0,493 | +0.064 | 0,079 | oui |
| [0.44, 0.46) | 155 | 0,449 | 0,406 | -0.043 | 0,077 | oui |

Brier out-of-fold global : 0,1332. Courbe de calibration de l'étape 3 : `calibration_curve.png`.

![Calibration](threshold_calibration.png)

## 6. Valeurs de la gate

Règle écrite avant les chiffres (voir la docstring de `pipelines/thresholds.py`) : marge = 2 écarts-types de bruit
(bruit de la référence + bruit d'une mesure sur environ 4500 lignes), arrondie vers le bas.

| Métrique | Valeur de référence | Bruit référence (σ) | Bruit test (σ) | Contrôle bootstrap 4500 lignes | Valeur retenue |
|---|---|---|---|---|---|
| Rappel (p ≥ 0,18) | 0,715 | 0,0068 | 0,0143 | 0,0143 | `min_recall` = **0.68** |
| Précision (p ≥ 0,18) | 0,406 | 0,0053 | 0,0117 | 0,0118 | `min_precision` = **0.38** |
| PR-AUC | 0,555 | 0,0082 | 0,0173 | 0,0173 | `min_pr_auc` = **0.38** ; `tolerance_pr_auc` = **0.015** |

- Niveau du hasard pour la PR-AUC : 0,221 (taux de défaut). `min_pr_auc` est à mi-chemin entre le hasard et la référence.
- Le modèle de référence passe sa propre gate : rappel oui, précision oui, PR-AUC oui.
- Un score aléatoire échoue : rappel 0,818, précision 0,221 (min 0.38), PR-AUC 0,218 (min 0.38).

## 7. Limites

- Les coûts sont supposés ; changer leurs rapports change les seuils et les zones.
- Valeurs hors-échantillon sur le jeu d'entraînement ; le jeu de test fixe sert une seule fois par candidat, à l'étape 5.
- Les valeurs de la gate sont fixées pour la logistique recalibrée ; elles ne doivent pas être relâchées pour laisser passer un candidat.
