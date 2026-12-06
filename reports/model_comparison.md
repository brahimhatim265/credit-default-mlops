# Comparaison des modèles : régression logistique et HistGradientBoosting

Règle écrite avant tout résultat (voir `pipelines/compare_models.py`). Toutes les valeurs
sont **out-of-fold sur `train.csv`** (21000 lignes, 5 plis, graine 42) : le jeu de test n'est pas lu.

## Candidats

| Modèle | Hyperparamètres | cv_pr_auc ± σ | cv_brier | Rappel au seuil | Précision au seuil | Recalibration | Écart max (zone 0,2-0,7) | Part d'examen | Temps (s, approx.) |
|---|---|---|---|---|---|---|---|---|---|
| régression logistique | C=1.0, max_iter=1000 | 0.501822 ± 0.008077 | 0.140241 | 0.5972 | 0.4245 | isotonic | 0.0115 | 0.1623 | 15 |
| HistGradientBoosting #1 | learning_rate=0.05, max_iter=200, max_leaf_nodes=15 | 0.555489 ± 0.008170 | 0.133218 | 0.7152 | 0.4060 | none | 0.0480 | 0.2377 | 3 |
| HistGradientBoosting #2 | learning_rate=0.05, max_iter=200, max_leaf_nodes=31 | 0.554373 ± 0.008273 | 0.133404 | 0.7145 | 0.4063 | none | 0.0252 | 0.2352 | 4 |
| HistGradientBoosting #3 | learning_rate=0.1, max_iter=200, max_leaf_nodes=15 | 0.554220 ± 0.008185 | 0.133311 | 0.7109 | 0.4057 | none | 0.0092 | 0.2337 | 2 |
| HistGradientBoosting #4 | learning_rate=0.1, max_iter=200, max_leaf_nodes=31 | 0.554043 ± 0.008126 | 0.133677 | 0.7128 | 0.4059 | none | 0.0207 | 0.2320 | 3 |

Meilleure combinaison HistGradientBoosting (par `cv_pr_auc`) : **HistGradientBoosting #1**.

σ = écart-type de la PR-AUC d'un modèle sur les tirages bootstrap des lignes du train. Le temps (entraînement des 5 plis, éventuelle recalibration et ajustement final) dépend de la machine.

## Test du gain

Écart delta = `cv_pr_auc`(HGB) − `cv_pr_auc`(régression logistique) = **0.053668**.
Bruit sigma (bootstrap apparié, 1000 tirages) = **0.004425**, donc 2 sigma = 0.008850.

## Conditions pour retenir HistGradientBoosting

1. [OK] delta cv_pr_auc = 0.053668 ; 2 sigma = 0.008850
2. [OK] ecart maximal en zone 0,2-0,7 = 0.0480 (limite 0.05)
3. [OK] part d'examen = 0.2377 (entre 0.15 et 0.25)

## Décision : **HistGradientBoosting**

Les trois conditions sont remplies : HistGradientBoosting est retenu, avec les hyperparamètres de la ligne HistGradientBoosting #1.

Limites : le choix de la meilleure des 4 combinaisons favorise légèrement HGB (la règle de 2 sigma en tient compte) ; les chiffres décrivent le jeu d'entraînement, pas le futur.
