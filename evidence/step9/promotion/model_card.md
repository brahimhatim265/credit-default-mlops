# Model card : hist_gradient_boosting (modèle final)

> Générée automatiquement par `pipelines/model_card.py` à partir des fichiers du dépôt : aucun
> chiffre n'est saisi à la main. Projet pédagogique (cycle de vie MLOps), pas un produit bancaire.

## 1. Usage prévu et hors usage

- **Usage prévu** : aide à la décision (accepter / examiner / refuser) pour des demandes de crédit
  à la consommation du type de celles du jeu UCI. Le modèle estime une probabilité de défaut ;
  l'issue « examen manuel » laisse la décision à un analyste.
- **Hors usage** : pas d'usage automatique sans supervision humaine ; pas de réutilisation sur un
  autre contexte (autre pays, autre période, autre produit) sans nouvelle validation ; pas de
  décision réelle sur des personnes (coûts hypothétiques, données de 2005).

## 2. Données

- UCI « Default of Credit Card Clients » (Yeh & Lien, 2009), licence CC BY 4.0, téléchargé le
  2026-12-02. Citation : Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the predictive accuracy of probabilistic estimates of default of credit card clients.* Expert Systems with Applications, 36(2), 2473-2480.
- Fichier brut `default of credit card clients.xls` (non modifié), SHA256 : `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
- 30000 lignes, taux de défaut 22.12 %. **Pas de date par ligne** : pas
  de découpage temporel possible. Découpage stratifié, graine 42 :

| Lot | Lignes | Part du total | Défauts | Proportion de défauts |
|---|---|---|---|---|
| `train` | 21000 | 70.00% | 4645 | 22.12% |
| `test` | 4500 | 15.00% | 995 | 22.11% |
| `feedback_retrain` | 2250 | 7.50% | 498 | 22.13% |
| `feedback_monitor` | 2250 | 7.50% | 498 | 22.13% |

Doublons de contenu (gardés, décision #44) :

Sur les colonnes de `prepared.csv` (les 21 variables + `default`), 75 lignes sont identiques à une autre (gardées, décision #44). Ce chiffre est plus grand que les 35 de l'étape 1, qui comptaient aussi `SEX` et `MARRIAGE` (deux clients au même profil mais de sexe ou de statut marital différent ne sont des doublons que pour le modèle, qui ne voit pas ces colonnes). Le découpage se faisant par ligne, certaines copies se retrouvent dans des lots différents.

- Lignes dont le contenu apparaît dans plusieurs lots : 65
- Contenus distincts concernés : 31
- Lignes du test dont le contenu existe aussi dans le train : 8 / 4500

On le documente sans le corriger. Le risque est une très légère surestimation des performances mesurées sur le test (un client « jumeau » déjà vu à l'entraînement).

## 3. Variables

- 21 variables d'entrée : `LIMIT_BAL`, `AGE`, `EDUCATION`, `PAY_1`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`, `BILL_AMT1`, `BILL_AMT2`, `BILL_AMT3`, `BILL_AMT4`, `BILL_AMT5`, `BILL_AMT6`, `PAY_AMT1`, `PAY_AMT2`, `PAY_AMT3`, `PAY_AMT4`, `PAY_AMT5`, `PAY_AMT6`.
- **Exclues du modèle** : `SEX` et `MARRIAGE` (variables protégées, réservées à l'audit d'équité)
  et `ID`. `AGE` et `EDUCATION` sont conservées comme facteurs de risque (décision #7).
- `EDUCATION` : les valeurs 0, 5, 6 deviennent 4 (« autre »), dans le Pipeline
  (fonction `clean_education`), jamais en dehors.

## 4. Modèle

- Type : `hist_gradient_boosting`, un seul `Pipeline` scikit-learn (nettoyage d'`EDUCATION`,
  sélection des colonnes par nom, modèle). Hyperparamètres : `learning_rate` = 0.05, `max_iter` = 200, `max_leaf_nodes` = 15. Graine : 42.
  Pas de `class_weight` (décision #14).
- Calibration : **Aucune recalibration.** Règle écrite avant les résultats : on recalibre seulement si, dans la zone des seuils, l'écart de calibration dépasse la limite ET si le Brier baisse d'au moins 1 %. Écart de calibration maximal mesuré : 0.013236, pour une limite de 0.050000 (`reports/calibration_report.md`).
- Environnement : python 3.11.18, scikit-learn 1.9.1, mlflow 3.18.0, pandas 3.1.2, numpy 2.4.6.

## 5. Métriques

**Bloc A : out-of-fold sur le train** (validation croisée, le jeu de test n'est pas lu).

- `cv_pr_auc` : 0.554000
- `cv_roc_auc` : 0.781378
- `cv_brier` : 0.133932
- `cv_recall_at_threshold` : 0.710675
- `cv_precision_at_threshold` : 0.403511
- `cv_f1_at_threshold` : 0.514752

Incertitude : écart-type de la PR-AUC sur 1000 tirages bootstrap du train = 0.008170 (`reports/model_comparison.md`).

**Bloc B : mesures uniques sur le jeu de test fixe** (4500 lignes), faites par la gate qualité,
une seule fois pour ce candidat (positif : score ≥ `accept_below`). Empreinte SHA256 du jeu de
test : `6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce`.

- `pr_auc` : 0.548925 ; `brier` : 0.135642
- `recall_at_threshold` : 0.688442 ;
  `precision_at_threshold` : 0.402704 ;
  `f1_at_threshold` : 0.508160

## 6. Seuils et coûts

- `accept_below` = 0.180000, `reject_from` = 0.400000
  (`configs/thresholds.yaml`, dérivés des coûts). Règle de l'API : score < `accept_below` →
  accepté ; `accept_below` ≤ score < `reject_from` → examen manuel ; score ≥ `reject_from` →
  refusé.
- **Les coûts sont des hypothèses** (`configs/costs.yaml`), pas des mesures d'une banque réelle :
  accepter un défaut = 100, refuser un bon client = 30, un examen manuel =
  18 (seuls les rapports comptent).
- Répartition attendue accepté / examiné / refusé : sur le jeu de test (audit, ensemble des
  clients) 0.622000 / 0.230222 /
  0.147778. Part d'examen hors-échantillon (train, validation croisée) : 0.237667. 

## 7. Résumé de l'audit d'équité

Audit léger sur le jeu de test fixe, par groupes `SEX` et tranches d'`AGE`
(rapport complet : `reports/fairness_report.md`, tableau : `reports/fairness_table.csv`). Écarts
maximaux observés entre groupes, **descriptifs** :

- `SEX`, taux d'acceptation automatique : écart maximal observé 0.018282 (« 2 » 0.629301 contre « 1 » 0.611018), intervalle à 95 % [-0.010601 ; 0.047304].
- `SEX`, taux de faux refus : écart maximal observé 0.007739 (« 1 » 0.075986 contre « 2 » 0.068246), intervalle à 95 % [-0.009488 ; 0.025846].
- `SEX`, rappel : écart maximal observé 0.009376 (« 1 » 0.694030 contre « 2 » 0.684654), intervalle à 95 % [-0.049661 ; 0.067108].
- `AGE`, taux d'acceptation automatique : écart maximal observé 0.086066 (« 30–39 » 0.654412 contre « 50+ » 0.568345), intervalle à 95 % [0.033825 ; 0.139112].
- `AGE`, taux de faux refus : écart maximal observé 0.041758 (« 50+ » 0.100313 contre « 30–39 » 0.058555), intervalle à 95 % [0.010123 ; 0.081321].
- `AGE`, rappel : écart maximal observé 0.032157 (« 50+ » 0.704082 contre « 30–39 » 0.671924), intervalle à 95 % [-0.076395 ; 0.129456] (taux fragile : petit effectif).

Ces écarts sont des faits observés : ils ne prouvent ni l'absence ni la présence de
discrimination, et l'audit ne conclut ni à l'équité ni à son contraire. Limites de l'audit :

1. `AGE` est **une variable du modèle** : l'audit par tranches d'âge teste donc un **effet direct** (pas un proxy).
2. `EDUCATION` et `AGE` peuvent servir de **proxys** à des groupes protégés ou à la **classe sociale**.
3. **Retirer `SEX` et `MARRIAGE` ne garantit pas l'équité** (d'autres proxys sont possibles) ; un écart faible sur `SEX` n'est pas une preuve d'absence de biais.
4. Les écarts de taux entre groupes peuvent venir de **différences de taux de défaut observés** autant que du modèle : l'audit ne démêle pas les causes.
5. Jeu de test unique de 4500 lignes : l'incertitude est réelle et les petits groupes sont peu précis (voir les intervalles et le marquage « fragile »). L'écart entre groupes extrêmes est choisi après avoir regardé les taux : il est plus grand qu'un écart entre deux groupes fixés à l'avance, et son intervalle n'en tient pas compte.
6. Données de **Taïwan, 2005**, 30 000 clients : aucune garantie de représentativité pour un autre contexte.
7. L'audit porte sur les **groupes `SEX` et `AGE` seulement** : pas d'analyse croisée, pas de `MARRIAGE` ni d'`EDUCATION` comme groupes.
8. Le scoring de crédit est généralement classé parmi les **usages à haut risque** dans le cadre réglementaire européen sur l'IA, et l'issue « **examen manuel** » apporte une **supervision humaine** ; **ce n'est pas un avis juridique** (aucun article n'est cité : le texte officiel doit être vérifié avant de citer quoi que ce soit de précis).

## 8. Limites connues

- Calibration sous la limite de la règle : écart maximal 0.013236 pour une limite de 0.050000, dans la zone
  des seuils (voir section 4).
- **Marges de la gate** (mesure moins seuil) : `pr_auc_vs_production` +0.020519 ; `pr_auc_floor` +0.168925 ; `recall_at_threshold` +0.008442 ; `precision_at_threshold` +0.022704. La plus faible :
  `recall_at_threshold` (+0.008442) ; c'est la condition qui s'écarterait le plus vite de son
  seuil avec un autre échantillon de test.
- **Test à usage unique** : le même jeu de test fixe sert à tous les candidats (une évaluation par
  candidat, plus la lecture descriptive de l'audit) ; il ne sert pas à choisir le modèle.
- **Doublons à cheval sur plusieurs lots** : voir la section 2 (gardés, non corrigés).
- **Données de 2005 à Taïwan** (30 000 clients) : pas de garantie ailleurs ni aujourd'hui.
- **Monitoring et feedback simulés** : voir la section 9.

## 9. Fonctionnalités simulées ou limitées

| Élément | Nature | Limite à déclarer |
|---|---|---|
| Dérive des données (#25a) | Simulée par script | Pas observée en production |
| Changement de population (#25b) | Simulé par rééchantillonnage | Labels réels, mais distribution fabriquée ; ne dégrade pas le modèle |
| Dégradation de performance (#25c) | Simulée par inversion partielle de labels | Concept drift artificiel, jamais observé en réel |
| Réentraînement (#26) | Décision journalisée, pipeline relancé à la main | Pas de réentraînement automatique |
| Feedback (#23) | Rejeu d'un lot mis de côté | Pas de vérité terrain réelle différée |
| Coûts (#15) | Hypothèses | Non issus d'une banque réelle |
| Absence de date par ligne | Contrainte du dataset | Pas de split temporel possible |
| Test fixe (#11) | Choix méthodologique | Tous les candidats évalués sur le même jeu |
| Équité (#7, #28) | Audit léger | Proxys possibles, pas de garantie d'équité |
| Mise en production (#37, #40) | Promotion par scripts locaux (`promote.py`, `release.py`) ; CI sans déploiement | Pas de déploiement continu automatisé vers un serveur |

## 10. Contexte de réentraînement (feedback simulé)

Ce modèle n'est **pas** celui du pipeline principal : il a été réentraîné dans le scénario
`promotion` de l'étape 9 (boucle de vie), avec les mêmes hyperparamètres et la même
graine, sur **23250 lignes** = 21000 lignes du jeu
d'entraînement + **2250 lignes de feedback SIMULÉ** (rejeu d'un lot du
jeu de données par l'API, décision #23 ; ce n'est pas du feedback de clients réels).

- Labels du feedback différents de ceux du lot d'origine : 0
  (0 attendu pour le scénario nominal ; non nul dans le scénario dégradé, par construction).
- SHA256 du jeu de réentraînement : `792b086da5cd2bd9f1428c745cb363402c1bd79162276c1254dbd548f69ed05b`.
- SHA256 du CSV de feedback : `73dec0d54eb5f78e65339049f7bd5016aa4fffb1e86bd03774cc91676a7d9665` ; du journal de rejeu :
  `136525cc1f5dbd937ffee99ea71d54b47dab591fe7bba957484b392a4e324d25`.
- La distribution de référence de la dérive (`reference_distribution.json`) décrit ce jeu de
  réentraînement, pas le jeu d'entraînement seul.
- La gate a évalué ce modèle sur le **même jeu de test fixe**, qui n'a jamais été mélangé au
  feedback. Les chiffres de la section 5 ne disent rien de la performance en production réelle.

<!-- model-card-check {"model_type": "hist_gradient_boosting", "status": "passed", "test_metrics": {"brier": 0.13564155928808272, "f1_at_threshold": 0.5081602373887241, "pr_auc": 0.5489246973377753, "precision_at_threshold": 0.4027042915931805, "recall_at_threshold": 0.6884422110552764}, "test_set_sha256": "6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce"} -->
