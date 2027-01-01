# Cycle de vie MLOps d'un modèle de risque de crédit

**Auteurs** : Brahim (données, modèle, registre, barrière de qualité) et Hamza (service, conteneurs, intégration continue, monitoring)
**Module** : MLOps · **Encadrant** : [à compléter] · **Date** : [à compléter] · **Dépôt** : `credit-default-mlops`

---

## Sommaire

1. Introduction et résultats
2. Organisation et architecture
3. Données et protocole d'évaluation
4. Modèle, calibration et seuils de décision
5. Reproductibilité et qualité logicielle
6. Barrière de qualité et mise en production
7. Service et déploiement
8. Monitoring, dérive et alertes
9. Réentraînement, promotion, refus et retour arrière
10. Équité et fiche du modèle
11. Limites et éléments simulés
12. Conclusion
Annexe. Où vérifier chaque affirmation

---

## 1. Introduction et résultats

**Cas d'usage.** Un établissement reçoit des demandes de crédit à la consommation. Pour chacune, un service estime la probabilité que le client **fasse défaut le mois suivant** et rend l'une de trois issues : **accepter**, **faire examiner par un analyste**, ou **refuser**. Les données sont celles du jeu public UCI *Default of Credit Card Clients* (30 000 clients, Taïwan, 2005).

**Objectif.** Le but n'est pas d'obtenir la meilleure performance de prédiction, mais de **maîtriser tout le cycle de vie d'un modèle** : données tracées, entraînement reproductible, barrière de qualité avant toute mise en production, déploiement contrôlé, surveillance, et retour arrière en cas de dégradation. Une partie importante du rapport porte sur ce qui est simulé et sur les limites de nos démonstrations.

**Résultats en bref.**

| Indicateur | Valeur |
|---|---|
| Modèle de référence en production | HistGradientBoosting (v4 sur le registre de Brahim ; v2 sur le registre local de Hamza lors des scénarios) |
| PR-AUC sur le jeu de test fixe | 0,543406 |
| Rappel / précision au seuil de décision 0,18 | 0,696482 / 0,401739 |
| Score de Brier | 0,136117 |
| Répartition des issues sur le test | 61,67 % acceptés · 23,62 % examinés · 14,71 % refusés |
| Reproductibilité | `make start` pour le démarrage complet ; deux exécutions du pipeline donnent des métriques identiques à l’octet (preuves historiques) |
| Démonstrations de bout en bout | promotion, refus d'un candidat dégradé, retour arrière |

Le **rappel** mesure la part des vrais défauts détectés ; la **précision**, la part des clients signalés qui feront réellement défaut ; la **PR-AUC**, la qualité du classement des clients par risque (adaptée à une classe minoritaire, ici 22 % de défauts).

---

## 2. Organisation et architecture

### 2.1 Travail en binôme

Nous avons réparti le projet en deux blocs qui avancent en parallèle : **Brahim** (données, modèle, registre, barrière de qualité, audit) et **Hamza** (API, conteneurs, intégration continue, monitoring, scripts de mise en production et de retour arrière, démarrage reproductible de l’ensemble). Pour que chacun puisse travailler seul, les interfaces entre les deux blocs (variables d'entrée du modèle, format des réponses de l'API, schéma de la base de journalisation, métriques exposées) ont été **écrites et versionnées** dans `docs/` avant le développement. Toute modification d'une interface passe par une demande de fusion relue par l'autre personne. La branche principale est **protégée** : quatre contrôles automatiques et une relecture sont obligatoires avant fusion.

### 2.2 Architecture

```
 données brutes (UCI, empreinte SHA256)
        │   make pipeline (DVC)
        ▼
 prepare ─► split ─► reference ─► train ─► gate ─► audit ─► model_card
                                    │         │
                                    └─ MLflow : runs, métriques, étiquettes, artefacts
                                                 │
   promote.py : gate réussie ─► registre : nouvelle version + alias « staging »
                                                 │
   release.py : test de fumée ─► alias « production » ─► rechargement de l'API
                                                 │
   API FastAPI (/predict, /feedback, /health, /metrics) ◄── models:/credit_default_model@production
        │  journalise dans SQLite (prédictions, feedback)
        └─► Prometheus ─► Grafana · Alertmanager ─► webhook de décision ─► rollback.py
```

| Brique | Choix | Raison |
|---|---|---|
| Données et pipeline | Git + DVC (sans stockage distant) | reproductibilité ; le fichier brut est dans Git avec son empreinte SHA256 |
| Suivi des expériences et registre | MLflow 3.18.0 dans `docker compose` | un seul serveur partagé ; **alias** `staging` et `production` à la place des « stages » dépréciés |
| Modèle | un seul `Pipeline` scikit-learn, prétraitement inclus | l'API envoie des entrées brutes ; aucune logique dupliquée entre entraînement et service |
| Service | FastAPI, validation stricte (Pydantic), SQLite en mode WAL, un seul worker | rejet des entrées inattendues ; trace de chaque prédiction avant la réponse |
| Observabilité | Prometheus, Grafana, Alertmanager, webhook | métriques de service, de dérive et de performance |
| Qualité | `ruff`, `pytest`, GitHub Actions | tests exécutables sans serveur MLflow ni DVC |

**Environnement identique à l'entraînement et au service.** Python 3.11, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.4.6, MLflow 3.18.0 et `skops` 0.16.0 sont verrouillés dans **un seul** `requirements.txt`, utilisé par l'entraînement, l'image de l'API et la CI. Un outil (`scripts/check_model_contract.py`) vérifie que les versions enregistrées avec le modèle sont celles du dépôt : un écart entraînerait des prédictions différentes entre l'entraînement et le service.

---

## 3. Données et protocole d'évaluation

### 3.1 Provenance et qualité

- Le fichier UCI d'origine (`.xls`, 5,5 Mo) est versionné **sans modification** ; son empreinte SHA256 est vérifiée à chaque préparation, qui s'arrête en cas d'écart. Licence CC BY 4.0 ; référence : Yeh et Lien (2009).
- 30 000 lignes, aucune valeur manquante, identifiants uniques, **22,12 % de défauts**.
- Valeurs non documentées : `EDUCATION` = 0 (14 lignes), 5 (280) et 6 (51) ; `MARRIAGE` = 0 (54 lignes). Les valeurs 0, 5 et 6 d'`EDUCATION` sont ramenées à 4 (« autre ») **à l'intérieur du Pipeline** par une fonction partagée avec l'API : les données restent brutes, et le modèle reçoit des entrées brutes.
- Les montants de facture peuvent être négatifs (remboursements) : c'est légitime, aucune borne minimale n'est imposée.
- **Doublons** : 75 lignes ont un contenu identique sur les colonnes que voit le modèle. Nous les avons gardées et documentées. Conséquence : 65 lignes (31 contenus) se retrouvent dans plusieurs lots, dont 8 lignes du test qui ont un jumeau dans le train. C'est une limite de l'évaluation, non corrigée.
- Le jeu de données **ne contient pas de date par ligne** : un découpage temporel est impossible.
- Des schémas de validation (pandera) rejettent un fichier invalide avec un message précis. La démonstration `make demo-fail-data` s'arrête avant tout entraînement (âge négatif, valeur de `PAY_3` hors plage, colonne manquante) sans rien écrire dans les données préparées.

### 3.2 Variables sensibles

`SEX` et `MARRIAGE` ne sont **jamais** des entrées du modèle, ne sont jamais envoyées à l'API (elle les rejette) et ne figurent pas dans la base de journalisation. Elles sont conservées dans un fichier d'audit séparé, utilisé uniquement pour mesurer l'équité (section 10). Deux tests automatiques garantissent qu'aucun module du modèle, du pipeline ou du service ne les utilise. `AGE` et `EDUCATION`, elles, sont des variables du modèle.

### 3.3 Découpage sans fuite

Découpage stratifié sur la cible, graine 42 :

| Lot | Lignes | Part | Défauts | Rôle |
|---|---|---|---|---|
| `train` | 21 000 | 70 % | 22,12 % | entraînement et choix du modèle (validation croisée) |
| `test` (**fixe**) | 4 500 | 15 % | 22,11 % | évaluation par la barrière de qualité, **une seule fois par candidat** |
| `feedback_retrain` | 2 250 | 7,5 % | 22,13 % | lot de réentraînement |
| `feedback_monitor` | 2 250 | 7,5 % | 22,13 % | lot de suivi : mesure de la performance après mise en production |

**Garde-fous contre la fuite d'information.**
- Tout le prétraitement est dans le Pipeline, donc ré-ajusté dans chaque pli de la validation croisée.
- Le jeu de test n'est lu que par une **liste fermée de modules** (découpage, empreinte lors de l'entraînement, barrière de qualité, audit d'équité), vérifiée par un test automatique.
- Les lots de feedback ne sont jamais mélangés au test ; les lignes du lot de réentraînement ne servent pas à mesurer le modèle qu'elles ont contribué à entraîner.

---

## 4. Modèle, calibration et seuils de décision

### 4.1 Choix du modèle

Nous comparons deux modèles : une régression logistique (référence) et un HistGradientBoosting. La **règle de choix a été écrite avant de lancer le second**, et appliquée uniquement sur des prédictions **hors-échantillon** du train (validation croisée à 5 plis) : le jeu de test n'a pas servi au choix.

| Modèle | PR-AUC (VC) ± σ | Brier (VC) | Rappel / précision à 0,18 | Part d'examen |
|---|---|---|---|---|
| Régression logistique + calibration isotonique | 0,501822 ± 0,008077 | 0,140241 | 0,5972 / 0,4245 | 16,23 % |
| **HistGradientBoosting** (taux d'apprentissage 0,05 ; 200 itérations ; 15 feuilles) | **0,555489 ± 0,008170** | **0,133218** | 0,7152 / 0,4060 | 23,77 % |

Le gain de PR-AUC (**0,053668**) vaut environ six fois le seuil de bruit retenu (2σ = 0,008850, écart-type d'un bootstrap apparié de 1 000 tirages, les mêmes lignes servant aux deux modèles). Les trois conditions de la règle (gain supérieur au bruit, calibration correcte dans la zone des seuils, part d'examen entre 15 et 25 %) sont remplies : HistGradientBoosting est retenu.

**Précision à apporter.** L'écart de calibration maximal du modèle retenu est de 0,048, juste sous la limite de 0,05 fixée à l'avance ; une autre combinaison d'hyperparamètres avait un écart de 0,0092 pour une PR-AUC presque identique, mais la règle écrite choisit la meilleure PR-AUC. Aucune recalibration n'a donc été appliquée. Nous n'utilisons **pas** de pondération des classes : elle fausserait les probabilités, alors que les seuils et les coûts n'ont de sens que si la probabilité est calibrée.

### 4.2 Seuils issus d'une matrice de coûts

La politique à trois zones découle d'une comparaison de coûts : **Ca** = accorder un crédit à un client qui fera défaut, **Cr** = refuser un bon client, **Cm** = un examen manuel. On accepte si `p < Cm/Ca`, on refuse si `p >= 1 − Cm/Cr`, on examine entre les deux (borne d’acceptation incluse, borne de refus exclue) ; la zone d'examen n'existe que si `Cm < Ca·Cr/(Ca+Cr)`.

Nous avons retenu **Ca = 100, Cr = 30, Cm = 18**, soit un **seuil d'acceptation de 0,18** et un **seuil de refus de 0,40**. Ces coûts sont des **hypothèses de travail**, choisies parmi trois jeux comparés pour que la part d'examen reste dans la capacité visée (au plus 25 % des demandes) : ce ne sont pas des coûts mesurés dans un établissement, et seuls leurs rapports comptent. Les seuils sont calculés par formule à partir d'un fichier de coûts, et lus par un fichier de configuration unique que l'API et la barrière de qualité utilisent.

Avec le modèle final, sur le test : **61,67 % acceptés, 23,62 % examinés, 14,71 % refusés** (sur le train, hors-échantillon : 23,8 % d'examen). **La marge est faible** : la capacité visée est de 25 %, et abaisser le seuil d'acceptation de 0,01 suffit à porter la part d'examen à 26,4 % (pire cas de la grille ±0,02 : 30,4 %). Avec la régression logistique, la part d'examen restait entre 11,6 % et 20,7 % : la calibration isotonique crée des paliers, tandis que HistGradientBoosting non recalibré est plus sensible au seuil.

---

## 5. Reproductibilité et qualité logicielle

`make pipeline` exécute `dvc repro` : sept étapes enchaînées (`prepare`, `split`, `reference`, `train`, `gate`, `audit`, `model_card`), chacune avec ses dépendances explicites (données, code, configurations, type de modèle). Les preuves archivées :

- une **seconde exécution sans changement ne recalcule rien** ;
- **deux exécutions complètes donnent des fichiers de métriques identiques à l'octet près** ;
- un **clone propre** (`make setup` puis `make pipeline`) produit le même verdict et les mêmes métriques ; seul l'identifiant du run change.

Chaque run MLflow enregistre les paramètres (type de modèle, hyperparamètres, graine 42, seuils), les métriques, et des étiquettes de traçabilité : commit Git, empreinte des données brutes, empreinte du fichier de verrouillage DVC, empreinte du jeu de test. Les métriques calculées sur le train sont préfixées `cv_` ; celles de référence (`pr_auc`, rappel, précision, Brier) ne sont produites que par la barrière de qualité, sur le test.

**Tests (mesures archivées avant la finalisation de l’étape 15).** `ruff` ne signale rien. Les trois suites ont été relancées sans serveur MLflow ni sorties DVC : tests de données (39 réussis, 4 ignorés), de modèle (414 réussis, 17 ignorés) et d'API (311 réussis). Avec les données et MLflow, les deux premières suites comptent 43 et 431 tests. Les tests ignorés portent un marqueur explicite et leur raison s'affiche.

### Démarrage reproductible du système complet (étape 15)

Le point d'entrée final est `make start`, exécuté depuis un clone Git neuf, avec Python 3.11, Docker Compose et les prérequis décrits dans le README. `scripts/init_environment.py` crée les répertoires et secrets locaux sans écraser une configuration existante ; `scripts/start_project.py` orchestre le démarrage. La commande prépare l'environnement virtuel et les dépendances, vérifie l'empreinte du fichier brut, initialise MLflow, puis initialise le registre si nécessaire : modèle factice, pipeline DVC complet, verdict de la gate, promotion vers staging, test de fumée et release. Elle démarre enfin l'API et les services d'observabilité, et contrôle la cohérence de la version servie.

Un modèle déjà validé en production est réutilisé sans réentraînement ni nouvelle version ; l'absence de staging après un rollback n'est pas une erreur dans cette situation. Les échecs de qualité, les alias incohérents et les échecs de rechargement ne sont pas contournés. Le test de clone neuf est isolé par le nom du projet Compose et ses volumes : le registre habituel n'est pas réinitialisé.

La partie F de la validation a été réalisée par Hamza ; le protocole couvre le premier démarrage, la vérification du service et des artefacts, la relance sans nouveau modèle, l’essai sans staging et la restauration de l’environnement initial. Un premier essai a échoué pendant l'installation de dépendances (DNS et résolution de `aiohttp` dans la sortie pip) ; l'échec ne concernait pas le pipeline ML. Le détail des exécutions, du commit testé et des états du registre doit être lu dans les traces de `evidence/hamza/step15/fresh-install/` (voir la matrice). La reproductibilité dépend toujours de la disponibilité des dépendances et des images ; le test n'est pas une installation hors ligne.

---

## 6. Barrière de qualité et mise en production

### 6.1 Les cinq conditions

Un candidat n'obtient l'alias `staging` que si **toutes** les conditions suivantes sont vraies. Elles sont mesurées sur le test fixe, **une seule fois par candidat** (un run déjà évalué est refusé).

| N° | Condition | Valeur |
|---|---|---|
| 1 | PR-AUC ≥ PR-AUC de la production − tolérance | tolérance 0,015 (ignorée tant que la production est un modèle factice) |
| 2 | PR-AUC ≥ plancher absolu | 0,38 |
| 3 | Rappel ≥ minimum (positif = score ≥ 0,18) | 0,68 |
| 4 | Précision ≥ minimum (même définition) | 0,38 |
| 5 | Tests de données et de modèle réussis | `make test-data test-model` |

**Origine des valeurs.** Elles viennent d'une règle écrite à l'avance : valeur de référence hors-échantillon moins deux écarts-types de bruit de mesure, arrondie vers le bas. Elles ne sont **jamais ajustées pour qu'un candidat passe**. Calculées d'abord pour la régression logistique (0,56 / 0,39 / 0,36), elles ont été recalculées pour le modèle final **avant** d'évaluer le moindre candidat réentraîné. La barrière refuse de s'exécuter si une valeur est absente, et refuse un candidat dont le test enregistré n'est pas le test fixe.

### 6.2 Circuit de promotion

`promote.py` enregistre la version et pose l'alias `staging` **uniquement** si le verdict est positif et si la fiche du modèle est cohérente ; il ne touche **jamais** à `production`. `release.py` lance un test de fumée sur une instance qui charge `staging` sans écrire dans la base, étiquette la version précédente, déplace l'alias `production`, puis recharge l'API. Le rechargement est **atomique** : si le nouveau modèle ne se charge pas, l'ancien reste en service. `rollback.py` effectue l’opération inverse. La release refuse un candidat marqué `rolled_back=true` ainsi qu’un staging absent ou invalide.

### 6.3 Démonstrations de la barrière

| Démonstration | Résultat |
|---|---|
| Candidat valide | verdict positif ; version enregistrée en `staging` ; `production` inchangée |
| Candidat volontairement dégradé (étiquettes mélangées à l'entraînement) | **rejeté** : PR-AUC 0,212201 (< 0,36 à l'époque) et précision 0,222397 (< 0,39) ; rien n'est enregistré ; le run est étiqueté « rejeté » et conserve son rapport |
| Fichier de données invalide | arrêt avant tout entraînement ; rapport de qualité ; sorties réelles intactes |

### 6.4 Première mise en production du vrai modèle

Dans le registre local de Brahim, la première release du modèle final a remplacé le modèle factice par la **version 4** : l'état de santé de l'API passe de la version 1 à la version 4, la version précédente est mémorisée, et les versions 1 à 3 sont intactes. Un outil de vérification compare chaque probabilité renvoyée par l'API à celle du modèle chargé en local : **écart maximal 0,000000 sur 28 lignes**. Les issues renvoyées respectent les seuils ; un champ `SEX` ou un âge de 17 ans sont rejetés (code 422).

---

## 7. Service et déploiement

- **API.** `POST /predict` valide les 21 champs (types, plages ; champ inconnu, absent ou nul → code 422 au format d'erreur unique), **journalise la prédiction avant de répondre**, et renvoie identifiant de requête, probabilité, issue, version du modèle et seuils en vigueur. `POST /feedback` associe le vrai label à une prédiction (un seul retour par requête ; 404 et 409 prévus). `GET /health`, `GET /metrics` et `POST /admin/reload`, ce dernier protégé par un jeton (refusé s'il n'est pas configuré, comparaison en temps constant).
- **Journalisation.** SQLite en mode WAL, un seul worker. Le test de concurrence (API Docker, accès en lecture contrôlé dans l’environnement du test) a réussi : **200 prédictions, 200 retours, 200 enregistrements joints et 505 instantanés de lecture concurrente**. L’accès direct à la base de production depuis WSL est exclu (décision #42). Le pipeline de réentraînement ne lit pas la base directement : il valide un export fourni par le service. L’export canonique est exécuté dans le conteneur sélectionné, en lecture seule, et délivre 25 colonnes : request_id, les 21 features brutes, default, model_version et timestamp du feedback. Les deux points d’entrée utilisent la même implémentation et le CSV antérieur est préservé en cas d’échec d’export.
- **Conteneurs.** `docker compose` lance `mlflow`, `api`, et pour le monitoring `prometheus`, `alertmanager`, `grafana` et `decision-webhook`. Les simulations utilisent une instance de l'API isolée, avec une base distincte par scénario, pour ne pas contaminer la production. L’image API embarque aussi les scripts requis par l’export. L’initialisation du jeton du webhook et de la configuration locale est intégrée au démarrage. Le contrat API est en version 1.3 ; le détail des commandes de déploiement et de diagnostic est dans le README et le runbook.
- **Intégration continue.** GitHub Actions exécute quatre contrôles obligatoires avant fusion (lint, tests de données et de modèle, tests d'API, validation de la composition Docker et construction de l'image). La CI **n'entraîne pas** le modèle complet, ne publie pas l'image et ne déploie pas : la mise en production reste contrôlée par les scripts de promotion.

---

## 8. Monitoring, dérive et alertes

**Métriques exposées** : volume, latence et erreurs par route ; distribution des scores ; issues par version du modèle ; dérive par variable ; et, à partir du feedback, nombre de retours, rappel et Brier par version.

**Mesure de dérive.** L'indice PSI compare la distribution des variables reçues à celle du train. Cette distribution de référence est calculée à l'entraînement (déciles dédoublonnés, extrémités ouvertes, valeurs elles-mêmes pour `PAY_*` et `EDUCATION`) et fournie avec les versions récentes du modèle. Le service calcule le PSI sur une fenêtre glissante de 500 prédictions de la version active (minimum 100), applique un epsilon de 10⁻⁶ aux proportions nulles et renormalise. Les intervalles respectent les bornes supérieures incluses (searchsorted side=left) ; toutes les valeurs catégorielles légales sont conservées, avant prétraitement. Une référence absente ou une fenêtre insuffisante rend la métrique indisponible, jamais artificiellement nulle.

**Alertes** (Prometheus) : `ServiceUnavailable` (API injoignable 30 s), `HighDataDrift` (PSI ≥ 0,25 avec un échantillon suffisant) et `ModelPerformanceDegraded` (rappel < 0,56 ou Brier > 0,20, avec au moins 200 retours). Alertmanager notifie un **webhook de décision** qui enregistre durablement chaque décision. Le **rollback automatique est désactivé par défaut** et protégé : le webhook refuse les rollbacks provenant d’une simulation. Les alertes de dérive et de performance exigent un franchissement pendant une minute. Pour le rollback automatique, la condition est plus stricte (rappel < 0,56 **et** Brier > 0,20), avec au moins 200 retours, au moins 30 positifs et 30 négatifs, contrôle de l’origine, vérification indépendante de métriques récentes et de la version servie, cible antérieure validée non factice et journal des tentatives. Le rappel minimum de la gate (0,68) et le seuil d’alerte critique (0,56) ont donc des objectifs différents : acceptation d’un candidat versus incident sévère en exploitation. La zone intermédiaire exige de la vigilance ; ces seuils ne sont pas validés sur un flux bancaire réel.

**Trois scénarios simulés** (500 retours chacun) :

| Indicateur | Stable | Changement de population | Concept drift |
|---|---:|---:|---:|
| Taux de défaut observé | 24,60 % | 33,20 % | 75,40 % |
| Rappel | 78,05 % | 87,35 % | 28,65 % |
| Score de Brier | 0,136381 | 0,162924 | 0,587331 |
| Taux d’acceptation | 59,20 % | 40,20 % | 59,20 % |
| Taux de revue | 25,20 % | 28,40 % | 25,20 % |
| Taux de refus | 15,60 % | 31,40 % | 15,60 % |
| PSI maximal | 0,048819 (`PAY_AMT4`) | 0,201775 (`PAY_2`) | 0,048819 (`PAY_AMT4`) |
| Alerte reçue | aucune | aucune | `ModelPerformanceDegraded` |

Le **PSI voit** le changement de population (les variables `PAY_1` à `PAY_6` dépassent 0,09) mais **pas** le concept drift (PSI identique au cas stable) ; les **métriques issues du feedback voient** le concept drift. C'est pourquoi les deux familles de signaux sont suivies. Dans le scénario de population, le PSI maximal (0,201775) reste **sous le seuil d'alerte de 0,25** : le changement est visible sur le tableau de bord mais n'a pas déclenché `HighDataDrift`. Ces trois scénarios ont été exécutés sur la version 2 du modèle réel enregistré dans le registre MLflow local de Hamza, à partir du lot `feedback_monitor`.

La distribution de référence du PSI est celle enregistrée avec le modèle et calculée sur les données d'entraînement.

Les métriques archivées confirment que la référence est disponible (`model_drift_reference_available = 1`) et qu'aucune fixture de test n'est utilisée (`model_drift_reference_fixture = 0`).

Le scénario de concept drift inverse 100 % des labels du scénario stable ; les scores, le PSI et les décisions restent identiques. Le webhook enregistre `ROLLBACK_REFUSED_SIMULATION`, aucune tentative automatique n’est enregistrée, et le registre ainsi que `/health` confirment que v2 reste en production. Une autre notification étiquetée production a reçu `ROLLBACK_DISABLED` ; elle ne prouve pas un incident réel de production. Preuves : `evidence/hamza/step14/scenarios/`.

Les scénarios restent des expérimentations simulées et ne constituent pas une validation sur des données réelles de production bancaire.

---

## 9. Réentraînement, promotion, refus et retour arrière

**Principe.** Le feedback est **simulé** : le lot de réentraînement canonique se nomme `feedback_retrain` (alias historique `feedback_train` dans certains journaux). Un lot mis de côté est rejoué par l'API (`/predict`, puis `/feedback` avec le vrai label, ou un label modifié selon le scénario). L'export est validé, puis fusionné au train par un script qui **bloque toute fuite** (identifiant déjà présent dans le train ou dans l'autre lot, identifiant en double, variables différentes de celles envoyées) et écrit un manifeste d'empreintes. Chaque scénario écrit ses rapports dans un dossier dédié : le pipeline principal reste reproductible (`dvc status` propre).

| | Promotion | Refus d'un candidat dégradé | Retour arrière |
|---|---|---|---|
| Entrée | 2 250 lignes de feedback aux labels réels (aucune différence) → 23 250 lignes | 2 250 lignes dont **900 labels inversés** (40 %, au hasard) | feedback dégradé rejoué sur la version 5 en production |
| Résultat | barrière **réussie** : PR-AUC 0,548925 (minimum vs production : 0,528406), rappel 0,688442, précision 0,402704 | barrière **échouée** : précision 0,354186 < 0,38 | alerte `ModelPerformanceDegraded` : rappel 0,408738, Brier 0,329266 sur 2 250 retours |
| Registre | version 5 en `staging`, puis en `production` ; version 4 mémorisée comme précédente | **aucune version créée** ; `production` inchangée | `rollback.py` : version 5 → version 4 ; `production` = 4 |
| Preuves | `evidence/step9/promotion/` | `evidence/step9/degraded/` | `evidence/step9/rollback/` |

Avant la barrière, une estimation par validation croisée sur le jeu dégradé montrait déjà la chute (PR-AUC 0,529052 contre 0,555489), sans utiliser le test. Les métriques de performance publiées par le service pour la version 5 ont été **recoupées par un recalcul indépendant** : mêmes valeurs.

**Points à signaler honnêtement.**
- Dans le scénario de refus, le candidat a été rejeté sur la **précision** seulement ; sa PR-AUC (0,543320) était presque celle de la production (0,548925) et satisfait la condition 1. La précision à seuil fixe a détecté un décalage de calibration que la PR-AUC n'a pas vu : un seul indicateur n'aurait pas suffi.
- Le lot dégradé de ce scénario vient du **lot de suivi** (limite du script de simulation). Le candidat rejeté n'a jamais été servi et la version 5 n'a pas été entraînée sur ce lot, mais cela déroge à la règle « le lot de suivi n'entraîne jamais un modèle ».
- Les marges du candidat promu sont faibles (rappel 0,688442 pour un minimum de 0,68).
- Le retour arrière démontré est **manuel**, après alerte et décision enregistrée ; le chemin automatique est implémenté et couvert par des tests simulés, mais aucun rollback automatique réel réussi n’est démontré (désactivé par défaut ; le webhook refuse les alertes simulées).
- Après le retour arrière, Brahim a retiré l’alias `staging` de la version 5 et posé les tags `rolled_back=true` et `rolled_back_reason` ; `production` = v4. Le script `release.py` refuse désormais les candidats marqués comme rétrogradés, et le démarrage n’exige pas de staging quand un modèle réel validé est déjà servi. Le retrait de staging et le marquage restent des opérations explicites de gestion du registre après une dégradation confirmée.

---

## 10. Équité et fiche du modèle

**Audit léger.** Une commande (`make audit`) mesure, sur le test fixe, par sexe et par tranche d'âge (< 30, 30–39, 40–49, 50+) : effectif, taux d'acceptation, d'examen et de refus, **taux de faux refus** (clients sains refusés) et rappel, avec des intervalles de Wilson à 95 % et un marquage des petits effectifs. Les prédictions de l'audit redonnent exactement les métriques de la barrière de qualité, sinon l'audit s'arrête. Il est **descriptif** : il ne modifie ni le modèle, ni les seuils.

| Groupe | n | Acceptation | Faux refus | Rappel |
|---|---:|---:|---:|---:|
| Ensemble | 4 500 | 0,616667 | 0,070471 | 0,696482 |
| `SEX` = 1 | 1 797 | 0,603784 | 0,076703 | 0,703980 |
| `SEX` = 2 | 2 703 | 0,625231 | 0,066351 | 0,691400 |
| Âge < 30 | 1 468 | 0,587875 | 0,079295 | 0,717718 |
| Âge 30–39 | 1 632 | 0,646446 | 0,057795 | 0,678233 |
| Âge 40–49 | 983 | 0,623601 | 0,069293 | 0,688259 |
| Âge 50+ | 417 | 0,585132 | 0,094044 | 0,704082 |

L'écart le plus marqué concerne les 50 ans et plus (faux refus 0,094044 contre 0,057795 pour les 30–39), mais ce groupe est le plus petit et ses intervalles sont larges. **Nous décrivons ces écarts sans les corriger et sans conclure ni à l'équité ni à une discrimination.** Les limites sont écrites dans le rapport d'audit : `AGE` est une variable du modèle (effet direct) ; `EDUCATION` et `AGE` peuvent servir de proxys ; retirer `SEX` et `MARRIAGE` ne garantit pas l'équité ; les écarts mêlent effet du modèle et différences de taux de défaut ; un seul jeu de test ; contexte taïwanais de 2005. Le scoring de crédit est généralement classé comme usage à haut risque dans le cadre réglementaire européen sur l'IA, l'issue « examen manuel » apportant une supervision humaine ; **ceci n'est pas un avis juridique**.

**Fiche du modèle.** Une fiche (`model_card.md`) est **générée automatiquement** par le pipeline, sans aucun chiffre saisi à la main : usage prévu et hors usage, données, variables, modèle, métriques d'entraînement et de test distinguées, seuils et hypothèses de coûts, résumé de l'audit, limites. Elle est **exigée par le script de promotion** : un modèle sans fiche cohérente ne peut pas être enregistré. Elle figure, avec la distribution de référence de la dérive, dans le dossier de chaque version promue depuis l’introduction de la model card (v4 dans le registre historique de Brahim ; les numéros diffèrent dans un registre neuf). Pour une version réentraînée, elle mentionne le feedback simulé.

---

## 11. Limites et éléments simulés

| Élément | Nature | Limite à déclarer |
|---|---|---|
| Feedback | rejeu d'un lot du jeu de données | pas de vérité terrain réelle différée |
| Changement de population, dérive des données | simulés par script ou rééchantillonnage | non observés en production |
| Concept drift | **inversion de labels au hasard** (et non chez des clients à faible risque, comme prévu au départ) | artificiel |
| Coûts de la matrice | hypothèses calibrées sur la capacité d'examen | non issus d'un établissement réel |
| Réentraînement | lancé à la main ; décision enregistrée | pas de réentraînement automatique |
| Retour arrière | manuel réel ; contrôleur automatique implémenté et testé avec des dépendances simulées | automatique désactivé par défaut, aucun succès automatique réel, simulations refusées |
| Jeu de test unique | choix méthodologique | tous les candidats sur le même jeu ; doublons à cheval sur plusieurs lots |
| Seuils de décision | dérivés des coûts, revérifiés pour le modèle final | part d'examen 23,8 % pour 25 % de capacité : 26,4 % si le seuil d'acceptation baisse de 0,01 |
| Calibration du modèle final | écart 0,048 (limite 0,05), aucune recalibration | proche de la limite |
| Mise en production | scripts locaux ; CI sans déploiement | pas de déploiement continu |
| Registre MLflow | volume local à chaque machine | chacun a son propre registre |
| Alertes de performance | rappel < 0,56 **ou** Brier > 0,20 ; autorisation rollback avec **et** | seuil critique distinct du rappel minimal de gate (0,68) ; choix expérimental documenté dans le runbook |
| Secrets et infrastructure | configuration locale, HTTP, SQLite et un worker | pas d’infrastructure distribuée, pas de verrou distribué ni de gestion de concurrence entre opérations manuelles et automatiques |
| Installation complète | dépendances verrouillées, images et modèle reconstruits localement | accès réseau et ports disponibles nécessaires ; pas de garantie d’installation hors ligne |
| Équité | audit léger | proxys possibles, pas de garantie |

---

## 12. Conclusion

Nous avons construit et démontré un cycle de vie complet autour d'un modèle de risque de crédit : des données tracées et validées, un démarrage complet reproductible en une commande (avec pipeline, gate et déploiement contrôlé au premier démarrage), une barrière de qualité à cinq conditions dont les valeurs ne sont jamais ajustées après coup, une promotion en deux temps (candidat puis production) avec rechargement atomique, une surveillance de la dérive et de la performance, et un retour arrière documenté. Les trois démonstrations de bout en bout (promotion, refus, retour arrière) reposent sur un feedback simulé, ce que nous avons affirmé à chaque fois.

**Ce que le projet nous a appris.**
- Un seul indicateur ne suffit pas : la précision à seuil fixe a détecté une dégradation que la PR-AUC ne voyait pas, et le PSI ne voit pas un changement de relation entre variables et défaut.
- Les marges de la barrière sont fines : le candidat promu dépasse le rappel minimum de 0,008442 seulement. Un bruit de mesure suffit à faire basculer un verdict.
- La reproductibilité n'est crédible que si elle est prouvée dans un clone propre.

**Si nous avions plus de temps** : recalculer les coûts et la sensibilité des seuils pour le modèle final ; entraîner une variante sans `AGE` ni `EDUCATION` pour comparer l'effet sur l'équité ; automatiser la mise en quarantaine après rollback confirmé avec une politique de concurrence partagée ; démontrer le rollback automatique sur un incident non simulé ; ajouter un stockage distant DVC et un déploiement déclenché par la CI.

---

## Annexe. Où vérifier chaque affirmation

| Affirmation | Fichiers |
|---|---|
| Données brutes non modifiées, empreinte, rejet d'un fichier invalide | `evidence/step1/` |
| Modèle factice, chargement par alias | `evidence/step2/` |
| Découpage, calibration | `evidence/step3/`, `reports/split_report.md` |
| Coûts, seuils, valeurs de la barrière | `evidence/step4/`, `reports/threshold_report.md`, `configs/` |
| Barrière, démonstrations, journal d'acceptation | `evidence/step5/`, `reports/acceptance_log.md` |
| Reproductibilité, choix du modèle | `evidence/step6/`, `reports/model_comparison.md` |
| Audit d'équité, fiche du modèle | `evidence/step7/`, `reports/fairness_report.md`, `reports/model_card.md` |
| Intégration, état de santé avant/après, écart API/local | `evidence/step8/` |
| Promotion, refus, retour arrière | `evidence/step9/` |
| Service, WAL, CI, monitoring, alertes, rollback sécurisé | `evidence/hamza/` |
| Démarrage complet, clone neuf, relance et isolation du registre | `scripts/init_environment.py`, `scripts/start_project.py`, `Makefile`, `evidence/hamza/step15/fresh-install/` |
| Procédures et décisions opérationnelles | `docs/runbook.md`, `decisions/decisions.md` |
| Index de toutes les preuves | `evidence/matrix.md` |
