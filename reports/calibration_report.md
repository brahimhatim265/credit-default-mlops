# Rapport de calibration (modèle de référence)

Probabilités **out-of-fold** sur le train (21000 lignes), validation croisée stratifiée à
5 plis, seed 42. Courbe : `reports/calibration_curve.png`
(`calibration_curve` de scikit-learn, 10 intervalles de **même largeur** :
les seuils 0,30 et 0,60 tombent sur des bords d'intervalles).

Une probabilité est calibrée quand, parmi les clients à qui on prédit 30 %, environ 30 %
font défaut. La courbe de fiabilité compare, par intervalle de probabilité prédite, la
probabilité moyenne prédite (axe x) à la fréquence réellement observée (axe y) : sur la
diagonale, c'est calibré.

## Règle de décision (écrite avant de regarder le résultat)

- Condition A : dans la zone des seuils (probabilité prédite entre 0,2 et 0,7), un intervalle
  d'au moins 100 lignes a un écart absolu supérieur à 0.05 avec la diagonale.
- Condition B : le Brier out-of-fold recalibré (validation croisée imbriquée) baisse d'au
  moins 1 % en relatif.
- On recalibre seulement si A **et** B. Si A est fausse, B n'est pas calculée.

## Ce qu'on observe

- Brier out-of-fold : **0.1445** ; Brier d'un modèle qui prédit toujours la prévalence
  (prévalence 22.12%, p(1-p) = 0.1723) : 0.1723. Un Brier plus
  bas que cette référence montre que le modèle apporte de l'information.
- PR-AUC 0.502, ROC-AUC 0.725 (out-of-fold).
- Intervalles de la zone des seuils (≥ 100 lignes) :
  - probabilité prédite ≈ 0.236 : fréquence observée 0.176 (écart -0.061, 6250 lignes)
  - probabilité prédite ≈ 0.349 : fréquence observée 0.366 (écart +0.017, 959 lignes)
  - probabilité prédite ≈ 0.452 : fréquence observée 0.550 (écart +0.099, 1192 lignes)
  - probabilité prédite ≈ 0.548 : fréquence observée 0.707 (écart +0.159, 869 lignes)
  - probabilité prédite ≈ 0.637 : fréquence observée 0.735 (écart +0.099, 461 lignes)
- Écart maximal dans la zone : **0.159** (règle : 0.05).

## Conclusion

**Recalibration nécessaire** (méthode `isotonic`) : les deux conditions sont vraies (gain relatif du Brier 2.9%).

## Après recalibration

- Brier out-of-fold : **0.1402** (avant : 0.1445).
- Écart maximal dans la zone des seuils : **0.012** (avant : 0.159).
- Intervalles de la zone (≥ 100 lignes) :
  - probabilité prédite ≈ 0.239 : fréquence observée 0.240 (écart +0.000, 1958 lignes)
  - probabilité prédite ≈ 0.340 : fréquence observée 0.352 (écart +0.012, 580 lignes)
  - probabilité prédite ≈ 0.452 : fréquence observée 0.448 (écart -0.004, 571 lignes)
  - probabilité prédite ≈ 0.548 : fréquence observée 0.558 (écart +0.011, 686 lignes)
  - probabilité prédite ≈ 0.661 : fréquence observée 0.659 (écart -0.002, 791 lignes)
- Les métriques `cv_*` de ce rapport et du run MLflow décrivent le modèle recalibré (celui qui est journalisé).
