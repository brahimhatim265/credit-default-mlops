# Rapport de calibration (modèle de référence)

Probabilités **out-of-fold** sur le train (23250 lignes), validation croisée stratifiée à
5 plis, seed 42. Courbe : `reports/calibration_curve.png`
(`calibration_curve` de scikit-learn, 10 intervalles de **même largeur**).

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

- Brier out-of-fold : **0.1520** ; Brier d'un modèle qui prédit toujours la prévalence
  (prévalence 24.41%, p(1-p) = 0.1845) : 0.1845. Un Brier plus
  bas que cette référence montre que le modèle apporte de l'information.
- PR-AUC 0.529, ROC-AUC 0.743 (out-of-fold).
- Intervalles de la zone des seuils (≥ 100 lignes) :
  - probabilité prédite ≈ 0.241 : fréquence observée 0.239 (écart -0.002, 4396 lignes)
  - probabilité prédite ≈ 0.342 : fréquence observée 0.356 (écart +0.015, 1763 lignes)
  - probabilité prédite ≈ 0.442 : fréquence observée 0.452 (écart +0.010, 823 lignes)
  - probabilité prédite ≈ 0.550 : fréquence observée 0.560 (écart +0.010, 593 lignes)
  - probabilité prédite ≈ 0.652 : fréquence observée 0.673 (écart +0.021, 1380 lignes)
- Écart maximal dans la zone : **0.021** (règle : 0.05).

## Conclusion

**Pas de recalibration** : la condition A est fausse (écart maximal dans la zone des seuils : 0.021 ≤ 0.05). La condition B n'a donc pas été évaluée.
