# Rapport du découpage (split)

Données : `data/processed/prepared.csv`, 30000 lignes, 22.12% de défauts. Seed : 42.

Protocole (décisions #11 et #43), stratifié sur `default` : 70 % entraînement, puis les 30 % restants coupés en deux moitiés (jeu de test fixe 15 % et lot de feedback 15 %), le lot de feedback étant lui-même coupé en deux moitiés disjointes.

| Lot | Lignes | Part du total | Défauts | Proportion de défauts |
|---|---|---|---|---|
| `train` | 21000 | 70.00% | 4645 | 22.12% |
| `test` | 4500 | 15.00% | 995 | 22.11% |
| `feedback_retrain` | 2250 | 7.50% | 498 | 22.13% |
| `feedback_monitor` | 2250 | 7.50% | 498 | 22.13% |

## Limite connue : doublons de contenu

Sur les colonnes de `prepared.csv` (les 21 variables + `default`), 75 lignes sont identiques à une autre (gardées, décision #44). Ce chiffre est plus grand que les 35 de l'étape 1, qui comptaient aussi `SEX` et `MARRIAGE` (deux clients au même profil mais de sexe ou de statut marital différent ne sont des doublons que pour le modèle, qui ne voit pas ces colonnes). Le découpage se faisant par ligne, certaines copies se retrouvent dans des lots différents.

- Lignes dont le contenu apparaît dans plusieurs lots : 65
- Contenus distincts concernés : 31
- Lignes du test dont le contenu existe aussi dans le train : 8 / 4500

On le documente sans le corriger. Le risque est une très légère surestimation des performances mesurées sur le test (un client « jumeau » déjà vu à l'entraînement).
