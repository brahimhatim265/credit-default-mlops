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
  automatique 0.6167, examen 0.2362, refus
  0.1471, faux refus 0.0705, rappel
  0.6965.
- Marquage « fragile » : un taux est marqué quand son dénominateur compte moins de 100
  lignes ou quand il repose sur moins de 30 événements ; un groupe est marqué « petit
  groupe » s'il a moins de 100 lignes.

## Résultats par groupe

Proportions entre 0 et 1, 4 décimales ici (le fichier `reports/fairness_table.csv` donne 6
décimales, les effectifs et les intervalles de tous les taux). Codes `SEX` du fichier UCI : 1 et 2.

### `SEX`

| Groupe | Effectif | Défaut observé | Acceptation auto. [IC 95 %] | Examen | Refus | Faux refus [IC 95 %] | Rappel [IC 95 %] | Marque |
|---|---|---|---|---|---|---|---|---|
| 1 | 1797 | 0.2237 | 0.6038 [0.5810 ; 0.6262] | 0.2415 | 0.1547 | 0.0767 [0.0639 ; 0.0919] | 0.7040 [0.6576 ; 0.7465] | — |
| 2 | 2703 | 0.2194 | 0.6252 [0.6068 ; 0.6433] | 0.2327 | 0.1421 | 0.0664 [0.0565 ; 0.0778] | 0.6914 [0.6531 ; 0.7272] | — |

### Tranches d'`AGE`

| Groupe | Effectif | Défaut observé | Acceptation auto. [IC 95 %] | Examen | Refus | Faux refus [IC 95 %] | Rappel [IC 95 %] | Marque |
|---|---|---|---|---|---|---|---|---|
| < 30 | 1468 | 0.2268 | 0.5879 [0.5625 ; 0.6128] | 0.2500 | 0.1621 | 0.0793 [0.0650 ; 0.0965] | 0.7177 [0.6671 ; 0.7634] | — |
| 30–39 | 1632 | 0.1942 | 0.6464 [0.6229 ; 0.6693] | 0.2292 | 0.1244 | 0.0578 [0.0464 ; 0.0717] | 0.6782 [0.6249 ; 0.7273] | — |
| 40–49 | 983 | 0.2513 | 0.6236 [0.5929 ; 0.6534] | 0.2289 | 0.1475 | 0.0693 [0.0531 ; 0.0900] | 0.6883 [0.6280 ; 0.7428] | — |
| 50+ | 417 | 0.2350 | 0.5851 [0.5373 ; 0.6314] | 0.2326 | 0.1823 | 0.0940 [0.0667 ; 0.1311] | 0.7041 [0.6074 ; 0.7854] | taux fragiles : recall |

## Lecture neutre des écarts observés

Écarts entre le groupe le plus haut et le groupe le plus bas de chaque variable (différence de
taux, avec un intervalle à 95 % de type Newcombe construit à partir des intervalles de Wilson) :

- `SEX`, taux d'acceptation automatique : le plus élevé « 2 » (0.6252), le plus bas « 1 » (0.6038) ; écart 0.0214, intervalle à 95 % [-0.0075 ; 0.0505] (l'intervalle contient 0).
- `SEX`, taux de faux refus : le plus élevé « 1 » (0.0767), le plus bas « 2 » (0.0664) ; écart 0.0104, intervalle à 95 % [-0.0068 ; 0.0284] (l'intervalle contient 0).
- `SEX`, rappel : le plus élevé « 1 » (0.7040), le plus bas « 2 » (0.6914) ; écart 0.0126, intervalle à 95 % [-0.0460 ; 0.0698] (l'intervalle contient 0).
- `AGE`, taux d'acceptation automatique : le plus élevé « 30–39 » (0.6464), le plus bas « 50+ » (0.5851) ; écart 0.0613, intervalle à 95 % [0.0094 ; 0.1143] (l'intervalle ne contient pas 0).
- `AGE`, taux de faux refus : le plus élevé « 50+ » (0.0940), le plus bas « 30–39 » (0.0578) ; écart 0.0362, intervalle à 95 % [0.0055 ; 0.0750] (l'intervalle ne contient pas 0).
- `AGE`, rappel : le plus élevé « < 30 » (0.7177), le plus bas « 30–39 » (0.6782) ; écart 0.0395, intervalle à 95 % [-0.0310 ; 0.1097] (l'intervalle contient 0).

Rapport entre le taux d'acceptation automatique d'un groupe et celui du groupe le plus favorisé
(descriptif, comparé à aucun seuil) :

- `SEX` (groupe le plus favorisé : « 2 ») : « 1 » 0.9657, « 2 » 1.0000.
- `AGE` (groupe le plus favorisé : « 30–39 ») : « < 30 » 0.9094, « 30–39 » 1.0000, « 40–49 » 0.9647, « 50+ » 0.9052.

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
