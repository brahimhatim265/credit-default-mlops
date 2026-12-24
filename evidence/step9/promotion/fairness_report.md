# Audit d'équité léger du modèle final

## Objet de l'audit

Décrire, sur le jeu de test fixe, comment le modèle final traite les groupes `SEX` et les tranches
d'`AGE` : taux d'acceptation automatique, d'examen manuel et de refus, taux de faux refus et
rappel, avec leur incertitude. **C'est une description, pas un jugement** : l'audit ne prouve ni que
le modèle soit équitable, ni qu'il discrimine, et il ne modifie rien (ni modèle, ni seuils, ni coûts,
ni valeurs de la gate).

Définitions (en une phrase chacune) :

- **Taux d'acceptation automatique** : part des clients du groupe dont le score est sous
  `accept_below` (acceptés sans examen).
- **Taux d'examen** / **taux de refus** : parts des clients envoyés à l'examen manuel
  (`accept_below` ≤ score < `reject_from`) ou refusés (score ≥ `reject_from`).
- **Taux de faux refus** : part des clients qui **n'ont pas fait défaut** et qui sont **refusés**,
  parmi les non-défauts du groupe.
- **Rappel** : part des clients qui ont fait défaut et dont le score est ≥ `accept_below` (non
  acceptés automatiquement), parmi les défauts du groupe.
- **Intervalle de Wilson à 95 %** : fourchette plausible d'un taux compte tenu de la taille du
  groupe ; plus le groupe est petit, plus elle est large.
- **Proxy** : variable qui, sans être protégée, porte une partie de l'information d'un groupe
  protégé.

## Données et modèle audités

- Modèle : `hist_gradient_boosting` (le modèle final déjà accepté par la gate qualité ; ses
  prédictions redonnent exactement les métriques de la gate).
- Jeu de test fixe : 4500 clients (SHA256 des octets : `6809328fd3ad4ef94f7caaa531b92cebf07d99cfc750af1a602f6666ac8213ce`),
  joint au fichier d'audit `data/audit/audit_columns.csv` par `ID`.
- Seuils (`configs/thresholds.yaml`) : `accept_below` = 0.180000,
  `reject_from` = 0.400000. Règle de l'API : score < `accept_below` → accepté ;
  `accept_below` ≤ score < `reject_from` → examen manuel ; score ≥ `reject_from` → refusé.
- Ensemble du jeu de test : défaut observé 0.2211, acceptation
  automatique 0.6220, examen 0.2302, refus
  0.1478, faux refus 0.0713, rappel
  0.6884.
- Marquage « fragile » : un taux est marqué quand son dénominateur compte moins de 100
  lignes ou quand il repose sur moins de 30 événements ; un groupe est marqué « petit
  groupe » s'il a moins de 100 lignes.

## Résultats par groupe

Proportions entre 0 et 1, 4 décimales ici (le fichier `reports/fairness_table.csv` donne 6
décimales, les effectifs et les intervalles de tous les taux). Codes `SEX` du fichier UCI : 1 et 2.

### `SEX`

| Groupe | Effectif | Défaut observé | Acceptation auto. [IC 95 %] | Examen | Refus | Faux refus [IC 95 %] | Rappel [IC 95 %] | Marque |
|---|---|---|---|---|---|---|---|---|
| 1 | 1797 | 0.2237 | 0.6110 [0.5883 ; 0.6333] | 0.2354 | 0.1536 | 0.0760 [0.0632 ; 0.0911] | 0.6940 [0.6473 ; 0.7371] | — |
| 2 | 2703 | 0.2194 | 0.6293 [0.6109 ; 0.6473] | 0.2268 | 0.1439 | 0.0682 [0.0583 ; 0.0798] | 0.6847 [0.6462 ; 0.7208] | — |

### Tranches d'`AGE`

| Groupe | Effectif | Défaut observé | Acceptation auto. [IC 95 %] | Examen | Refus | Faux refus [IC 95 %] | Rappel [IC 95 %] | Marque |
|---|---|---|---|---|---|---|---|---|
| < 30 | 1468 | 0.2268 | 0.6042 [0.5790 ; 0.6289] | 0.2371 | 0.1587 | 0.0731 [0.0594 ; 0.0898] | 0.6997 [0.6484 ; 0.7464] | — |
| 30–39 | 1632 | 0.1942 | 0.6544 [0.6310 ; 0.6771] | 0.2218 | 0.1238 | 0.0586 [0.0471 ; 0.0726] | 0.6719 [0.6184 ; 0.7213] | — |
| 40–49 | 983 | 0.2513 | 0.6175 [0.5867 ; 0.6474] | 0.2289 | 0.1536 | 0.0788 [0.0615 ; 0.1005] | 0.6883 [0.6280 ; 0.7428] | — |
| 50+ | 417 | 0.2350 | 0.5683 [0.5204 ; 0.6150] | 0.2422 | 0.1894 | 0.1003 [0.0720 ; 0.1382] | 0.7041 [0.6074 ; 0.7854] | taux fragiles : recall |

## Lecture neutre des écarts observés

Écarts entre le groupe le plus haut et le groupe le plus bas de chaque variable (différence de
taux, avec un intervalle à 95 % de type Newcombe construit à partir des intervalles de Wilson) :

- `SEX`, taux d'acceptation automatique : le plus élevé « 2 » (0.6293), le plus bas « 1 » (0.6110) ; écart 0.0183, intervalle à 95 % [-0.0106 ; 0.0473] (l'intervalle contient 0).
- `SEX`, taux de faux refus : le plus élevé « 1 » (0.0760), le plus bas « 2 » (0.0682) ; écart 0.0077, intervalle à 95 % [-0.0095 ; 0.0258] (l'intervalle contient 0).
- `SEX`, rappel : le plus élevé « 1 » (0.6940), le plus bas « 2 » (0.6847) ; écart 0.0094, intervalle à 95 % [-0.0497 ; 0.0671] (l'intervalle contient 0).
- `AGE`, taux d'acceptation automatique : le plus élevé « 30–39 » (0.6544), le plus bas « 50+ » (0.5683) ; écart 0.0861, intervalle à 95 % [0.0338 ; 0.1391] (l'intervalle ne contient pas 0).
- `AGE`, taux de faux refus : le plus élevé « 50+ » (0.1003), le plus bas « 30–39 » (0.0586) ; écart 0.0418, intervalle à 95 % [0.0101 ; 0.0813] (l'intervalle ne contient pas 0).
- `AGE`, rappel : le plus élevé « 50+ » (0.7041), le plus bas « 30–39 » (0.6719) ; écart 0.0322, intervalle à 95 % [-0.0764 ; 0.1295] (l'intervalle contient 0). Au moins un des deux taux est **fragile** (petit effectif).

Rapport entre le taux d'acceptation automatique d'un groupe et celui du groupe le plus favorisé
(descriptif, comparé à aucun seuil) :

- `SEX` (groupe le plus favorisé : « 2 ») : « 1 » 0.9709, « 2 » 1.0000.
- `AGE` (groupe le plus favorisé : « 30–39 ») : « < 30 » 0.9233, « 30–39 » 1.0000, « 40–49 » 0.9436, « 50+ » 0.8685.

Ce sont des faits observés sur ce jeu de test. Ils ne disent pas si l'écart vient du modèle, des
données ou du hasard.

## Limites

1. `AGE` est **une variable du modèle** : l'audit par tranches d'âge teste donc un **effet direct** (pas un proxy).
2. `EDUCATION` et `AGE` peuvent servir de **proxys** à des groupes protégés ou à la **classe sociale**.
3. **Retirer `SEX` et `MARRIAGE` ne garantit pas l'équité** (d'autres proxys sont possibles) ; un écart faible sur `SEX` n'est pas une preuve d'absence de biais.
4. Les écarts de taux entre groupes peuvent venir de **différences de taux de défaut observés** autant que du modèle : l'audit ne démêle pas les causes.
5. Jeu de test unique de 4500 lignes : l'incertitude est réelle et les petits groupes sont peu précis (voir les intervalles et le marquage « fragile »). L'écart entre groupes extrêmes est choisi après avoir regardé les taux : il est plus grand qu'un écart entre deux groupes fixés à l'avance, et son intervalle n'en tient pas compte.
6. Données de **Taïwan, 2005**, 30 000 clients : aucune garantie de représentativité pour un autre contexte.
7. L'audit porte sur les **groupes `SEX` et `AGE` seulement** : pas d'analyse croisée, pas de `MARRIAGE` ni d'`EDUCATION` comme groupes.
8. Le scoring de crédit est généralement classé parmi les **usages à haut risque** dans le cadre réglementaire européen sur l'IA, et l'issue « **examen manuel** » apporte une **supervision humaine** ; **ce n'est pas un avis juridique** (aucun article n'est cité : le texte officiel doit être vérifié avant de citer quoi que ce soit de précis).

## Ce que l'audit ne permet pas de conclure

L'audit ne permet pas de conclure :

- que le modèle soit équitable, ou qu'il ne le soit pas : un écart de taux est un **fait observé**, pas une preuve de discrimination, et l'absence d'écart n'est pas une preuve d'absence de biais ;
- pourquoi un écart existe (différence de profils de risque, effet direct d'`AGE`, proxys d'`EDUCATION`, hasard d'échantillonnage) ;
- ce qui se passerait avec d'autres clients, un autre pays ou une autre période ;
- si le rapport entre taux d'acceptation est « acceptable » : ce rapport est descriptif, il n'est comparé à aucun seuil (ni juridique, ni règle des 80 %).

## Pistes (non réalisées, aucune décision prise)

- un entraînement comparatif **sans `AGE` ni `EDUCATION`**, tracé dans MLflow, pour mesurer ce que ces variables changent (non réalisé : hors périmètre de cette étape) ;
- un suivi des mêmes taux par groupe **en production** (non réalisé).
