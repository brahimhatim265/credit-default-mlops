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

- Brier out-of-fold : **0.1332** ; Brier d'un modèle qui prédit toujours la prévalence
  (prévalence 22.12%, p(1-p) = 0.1723) : 0.1723. Un Brier plus
  bas que cette référence montre que le modèle apporte de l'information.
- PR-AUC 0.555, ROC-AUC 0.785 (out-of-fold).
- Intervalles de la zone des seuils (≥ 100 lignes) :
  - probabilité prédite ≈ 0.241 : fréquence observée 0.238 (écart -0.003, 2649 lignes)
  - probabilité prédite ≈ 0.342 : fréquence observée 0.348 (écart +0.007, 1335 lignes)
  - probabilité prédite ≈ 0.445 : fréquence observée 0.429 (écart -0.016, 704 lignes)
  - probabilité prédite ≈ 0.553 : fréquence observée 0.601 (écart +0.048, 439 lignes)
  - probabilité prédite ≈ 0.661 : fréquence observée 0.665 (écart +0.005, 1111 lignes)
- Écart maximal dans la zone : **0.048** (règle : 0.05).

## Conclusion

**Pas de recalibration** : la condition A est fausse (écart maximal dans la zone des seuils : 0.048 ≤ 0.05). La condition B n'a donc pas été évaluée.
