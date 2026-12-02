# Journal des décisions — Credit Default Model (v3)

> Fichier : `decisions/decisions.md`
> Version 3 : v2 + corrections issues de la relecture (scénarios de dérive, clé de jointure de l'audit, schémas brut/nettoyé, backend MLflow, mise en production simplifiée, seuils). Les décisions confirmées de la v2 sont inchangées. Les nouvelles décisions sont numérotées 35 à 38 pour ne pas décaler les références existantes.
>
> **Règle** : toute décision importante est datée, justifiée en une phrase et reliée à une preuve versionnée (fichier, rapport, commande, capture). Toute modification passe par une PR relue par l'autre membre.
>
> **Statuts** : `Décidé` (confirmé) · `À valider` (proposition à confirmer à deux) · `À fixer (J2)` (valeur à déterminer après le modèle de référence).
> **Responsables** : A = données, expérimentation, qualité, registre · B = service, déploiement, observabilité, rollback · A+B = ensemble.

---

## 1. Cadrage

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 1 | Décision prédictive | Accepter, examiner manuellement ou refuser une demande de crédit | A+B | À valider | | |
| 2 | Utilisateur bénéficiaire | Analyste crédit d'une banque | A+B | À valider | | |
| 3 | Dataset | UCI « Default of Credit Card Clients » (30 000 lignes, CC BY 4.0). SHA256 du fichier brut (calculée avec `sha256sum`, en plus des empreintes MD5 de DVC) notée dans le rapport. | A | Décidé | | |
| 4 | Cible | `default payment next month`, renommée `default` (1 = défaut). Colonne `ID` retirée des variables du modèle (conservée dans le fichier d'audit, voir #38). | A | À valider | | |
| 5 | Modèle | Régression logistique (référence) puis HistGradientBoosting. Un seul modèle final. Pas de deep learning. | A | À valider | | |
| 35 | Validation du sujet | Sujet validé en amont par le professeur (exigé par le sujet). | A+B | À valider | | Preuve à placer dans `evidence/` (e-mail ou capture) |

## 2. Données, variables et split

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 6 | Variables du modèle | **21 features** : `LIMIT_BAL`, `PAY_1`…`PAY_6`, `BILL_AMT1`…`BILL_AMT6`, `PAY_AMT1`…`PAY_AMT6` (19) + `AGE` + `EDUCATION`. | A+B | Décidé | | Contrat d'interface v1.1, sections 2 et 5 |
| 7 | Variables sensibles | **Règle** : les variables explicitement protégées dans les cadres usuels du crédit (`SEX`, `MARRIAGE`) sont exclues du modèle. `AGE` et `EDUCATION` sont conservées comme facteurs de risque, avec limite documentée. Les quatre colonnes restent dans les données pour l'audit d'équité. Limites à écrire dans le rapport : (1) `AGE` et `EDUCATION` peuvent servir de proxys à des groupes protégés ou à la classe sociale ; (2) retirer `SEX` et `MARRIAGE` ne garantit pas l'équité (autres proxys possibles). | A | Décidé | | Pas de comparaison à trois modèles (charge jugée trop lourde) ; audit léger sur le modèle final (#17) |
| 8 | Renommage de colonne | `PAY_0` (UCI) renommée `PAY_1` dans le pipeline. Un seul nom, partout (code, API, tests, rapport). | A | À valider | | |
| 9 | Valeurs non documentées | `EDUCATION` 0, 5, 6 → 4 (« autre ») : **fait partie du prétraitement du modèle** (car `EDUCATION` est utilisée). `MARRIAGE` 0 → 3 : audit uniquement. Les `PAY_*` à -2 et 0 sont conservés et documentés. | A | À valider | | Test dans `tests/data/` |
| 10 | Règles de qualité des données | Deux schémas : **brut** (à l'ingestion, tolère `EDUCATION` 0, 5, 6 et `MARRIAGE` 0, voir #9) et **nettoyé** (après prétraitement). Plages vérifiées sur le schéma nettoyé (`AGE` 18–100, `EDUCATION` dans {1,2,3,4}, `PAY_*` de -2 à 8, `LIMIT_BAL` > 0, `PAY_AMT*` ≥ 0). **Les valeurs négatives de `BILL_AMT*` sont légitimes : ne pas les rejeter.** Test de doublons. Pandera ou Great Expectations. | A | À valider | | Rapport qualité, cas nominal accepté + cas d'échec rejeté |
| 11 | Split et seed | Stratifié, seed 42 : 70 % train / 15 % test / 15 % feedback. **Pas de jeu de validation séparé** : sélection du modèle, hyperparamètres et calibration des seuils par **validation croisée sur le train uniquement**. Le jeu de test n'est utilisé qu'une fois par candidat, pour la gate. **Le jeu de test est fixe pour toutes les versions du modèle** (condition nécessaire pour que « pas de régression » ait un sens). Prétraitement ajusté sur train uniquement (test automatisé). Limite connue à écrire dans le rapport : tous les candidats sont évalués sur le même test. | A | Décidé | | `tests/data/` (absence de fuite), `dvc.lock` |
| 12 | Suivi des données et pipeline | **DVC** (local, sans stockage distant) : `dvc.yaml` et `dvc.lock` donnent étapes et empreintes (MD5, propres à DVC ; la SHA256 du fichier brut est calculée à part, voir #3). `make pipeline` appelle `dvc repro`. Seeds fixées, `requirements.txt` verrouillé. Repli sur SHA256 uniquement si DVC pose problème. | A | Décidé | | |
| 38 | Fichier d'audit | Fichier `data/audit/audit_columns.csv` produit **avant** le retrait de `ID` : `ID` + `SEX`, `MARRIAGE`, `AGE`, `EDUCATION`. Le split de #11 conserve `ID` (hors variables d'entrée) pour joindre ces colonnes aux lignes du jeu de test lors de l'audit (#28). `SEX` et `MARRIAGE` ne sont jamais transmises à l'API ni stockées dans `predictions`. | A | À valider | | |

## 3. Métriques, calibration, seuils et quality gate

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 13 | Métriques | **PR-AUC** pour comparer les modèles (indépendante du seuil). **Rappel et précision** sur la classe défaut, au seuil de décision, pour la gate. F1 en résumé. Score de Brier / courbe de calibration pour les probabilités. Accuracy non utilisée comme critère (78 % de non-défauts). | A | Décidé | | |
| 14 | Déséquilibre des classes | Split stratifié. **Pas de `class_weight="balanced"`** (il gonfle les probabilités et rend les seuils ininterprétables). Probabilités vérifiées par courbe de calibration ; recalibration (sigmoïde ou isotonique, sur CV du train) si nécessaire. | A | Décidé | | Correction de la v1 (incohérence #12 vs #9) |
| 15 | Matrice de coûts et seuils | Seuils **déduits de la matrice de coûts** (voir section 7), pas fixés à la main. Stockés dans `configs/thresholds.yaml` (source unique, lue par l'API et par la gate). Valeurs provisoires 0,30 / 0,60 jusqu'au calcul. Contrainte métier : l'examen manuel traite au plus 20 à 25 % des demandes ; cette capacité est la contrainte principale et les coûts en sont le reflet implicite (voir section 7). Calibration des seuils sur les prédictions out-of-fold du train, jamais sur le test. | A | À fixer (J2) | | |
| 16 | Définition du « positif » | Pour rappel et précision : **positif = score ≥ `accept_below`** (client non accepté automatiquement). Défini une fois dans `configs/gate.yaml` et dans le rapport. | A | Décidé | | |
| 17 | Quality gate | Promotion en `production` seulement si **toutes** les conditions sont vraies : (1) PR-AUC ≥ PR-AUC(production) − tolérance ; (2) rappel ≥ X ; (3) précision ≥ Y ; (4) PR-AUC ≥ plancher absolu (le premier modèle n'a pas de production à laquelle se comparer) ; (5) tests de données et de modèle verts. Valeurs de X, Y, tolérance et planchers dans `configs/gate.yaml`. **Ordre de calcul** : calibration → seuils → X et Y (ils dépendent de la définition du positif). Les valeurs sont fixées à partir du modèle de référence, justifiées dans ce fichier, et **jamais ajustées uniquement pour passer la gate**. En cas d'échec : non-promotion, rapport dans `reports/` indiquant la condition en échec, ligne dans ce journal. | A | À fixer (J2) | | |

## 4. Registre, serving et production

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 18 | Registre | MLflow Model Registry, modèle `credit_default_model`. **Alias `staging` et `production`** à la place des stages (dépréciés). À expliquer dans le rapport. Version de MLflow verrouillée (version récente gérant les alias). Le tableau de répartition, qui parle encore de « Staging/Production », est mis à jour. | A | Décidé | | |
| 19 | Chargement du modèle | L'API charge `models:/credit_default_model@production` au démarrage et à la demande via `/admin/reload`, **protégé par un jeton** (variable d'environnement, jamais dans Git). Modèle = un seul `sklearn Pipeline` (prétraitement + modèle) avec signature MLflow. | B | À valider | | |
| 20 | Rollback | Rollback = remettre l'alias `production` sur la version précédente, puis appeler `/admin/reload`. Preuve : journal, capture, test. | B | À valider | | |
| 21 | Identifiant de requête | `request_id` (uuid4) généré côté serveur, clé de jointure entre prédictions et feedback. | B | Décidé | | |
| 22 | Stockage | SQLite, tables `predictions` et `feedback` (schémas en annexe, à reprendre dans le contrat). Volume Docker partagé, mode WAL activé. Le pipeline de A lit la jointure pour le réentraînement. | B | À valider | | |
| 23 | Feedback simulé | Rejeu du lot de 15 % : pour chaque ligne, appeler `/predict`, récupérer le `request_id` renvoyé, puis appeler `/feedback` avec le vrai label. Les 21 features sont journalisées dans `predictions`. À signaler comme **simulé** dans le rapport. | B | Décidé | | |
| 24 | Stratégie de mise en production | **Promotion par alias** : candidat → alias `staging` → test de fumée (`/health`, quelques `/predict`) → alias `production` → `/admin/reload`. Un seul mécanisme de mise en production et de retour arrière (voir #20). Blue/green (deux conteneurs derrière un proxy) ou canary (répartition aléatoire du trafic dans l'API) seulement en bonus. | B | À valider | | |
| 36 | Backend MLflow | Registre et suivi des essais sur un backend **base de données** (SQLite, `mlflow.db`) avec dossier d'artefacts, dans un volume Docker partagé entre le pipeline de A et l'API de B ; ou serveur MLflow dans `docker compose`. À fixer en J1 : c'est le point de jonction entre A et B. L'API charge le modèle par `models:/credit_default_model@production` (#19). | A+B | À valider | | |
| 37 | CI (GitHub Actions) | À chaque PR : lint, tests unitaires et de contrat d'API, tests de données et de modèle sur un **petit échantillon** (le pipeline complet n'est pas relancé en CI), build de l'image Docker. A fournit ses tests, B écrit le workflow. Contenu exact à confirmer. | B | À valider | | |

## 5. Observabilité, dérive et alertes

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 25 | Dérive simulée | Script `scripts/simulate_drift.py`, **propriétaire : B**. Trois scénarios, tous à signaler comme **simulés** : (a) **dérive des données** : décalage de `LIMIT_BAL` et des `PAY_*`, détectée par PSI ou Evidently ; (b) **changement de population** : rééchantillonnage de lignes réelles en sur-représentant les gros retards `PAY_*` (labels authentiques) ; effets attendus : hausse du taux de refus, de la file d'examen manuel et du taux de défaut observé, **sans baisse de performance du modèle** (la PR-AUC dépend de la prévalence) ; (c) **dégradation de performance** : changement de la relation variables → défaut (concept drift), par exemple inversion d'une fraction des labels chez les clients à faible risque ; le rappel baisse et le score de Brier monte. Décaler uniquement les variables ou rééchantillonner ne dégrade pas la performance : limite à écrire dans le rapport. Le scénario (c) alimente la règle 2 de #26. | B | À valider | | |
| 26 | Alertes et décisions (innovation B) | **Alertmanager avec webhook de décision**. Deux règles distinctes : (1) **dérive des données** → alerte + décision de réentraînement ou d'examen (revenir à l'ancien modèle ne corrige pas un changement des données) ; (2) **baisse de performance mesurée par le feedback après une promotion** → rollback par l'alias. Action du webhook **minimale** : écrire la décision dans un journal et appeler le script de rollback pour la règle 2 ; pas de réentraînement lancé depuis Alertmanager (la décision de réentraîner est journalisée, le pipeline est relancé manuellement). La règle 2 ne se déclenche qu'après un **nombre minimal de feedbacks** (valeur dans le runbook) pour éviter les alertes bruitées. Seuils d'alerte et décisions associées dans le runbook. | B | À valider | | |
| 27 | Métriques exposées | Selon le contrat : latence, taux d'erreur, volume, distribution des scores, décisions par modèle, dérive par feature, feedback reçu, version du modèle. Prometheus + Grafana. | B | À valider | | |

## 6. Innovation, démo et collaboration

| # | Décision | Contenu | Resp. | Statut | Date | Justification / preuve |
|---|---|---|---|---|---|---|
| 28 | Innovation A | **Audit d'équité** léger sur le modèle final (taux d'acceptation et de faux refus par groupe : `SEX`, tranches d'`AGE` ; `AGE` étant une variable du modèle, l'audit teste un effet direct) + **model card générée automatiquement** dans le pipeline. | A | Décidé | | |
| 29 | Cas d'échec de la démo | A : données invalides **et** gate qui rejette (non-promotion explicite). B : dérive détectée puis rollback. | A+B | Décidé | | |
| 30 | Environnement | Windows avec **WSL2 (Ubuntu)**. Dépôt cloné dans `~` (jamais dans `/mnt/c/`). Docker Desktop avec intégration WSL. `.gitattributes` : `* text=auto eol=lf`. Makefile avec vraies tabulations. README : « testé sous Ubuntu (WSL2) et Linux ». | A+B | Décidé | | |
| 31 | Commande unique | `make pipeline` (A), `docker compose up` (B), `make all` qui enchaîne les deux. | A+B | Décidé | | |
| 32 | Langue | Code et commits en anglais ; **README, documentation et rapport en français**. | A+B | Décidé | | |
| 33 | Workflow Git | Une branche par fonctionnalité, PR relue par l'autre, jamais de commit direct sur `main`. Dépôt public si l'on veut la protection de branche (payante sur dépôt privé, à vérifier) ; sinon règle écrite entre nous. Convention : `feat:`, `fix:`, `docs:`, `test:`, `chore:`. | A+B | Décidé | | |
| 34 | Nom du dépôt | `credit-default-mlops` | A+B | Décidé | | |

---

## 7. Entrée à compléter : seuils issus de la matrice de coûts (#15)

**Notation** : Ca = coût d'un crédit accordé à tort · Cr = coût d'un bon client refusé à tort · Cm = coût d'un examen manuel (supposé fixe, l'examen levant le doute) · p = probabilité de défaut **calibrée**.

| Règle | Formule | Raisonnement |
|---|---|---|
| Refuser (sans examen) | p > Cr / (Ca + Cr) | on refuse quand p × Ca > (1 − p) × Cr |
| Accepter (avec examen) | p < Cm / Ca | on accepte quand p × Ca < Cm |
| Refuser (avec examen) | p > 1 − Cm / Cr | on refuse quand (1 − p) × Cr < Cm |
| Examiner | entre les deux seuils | |

La zone d'examen n'existe que si **Cm < Ca × Cr / (Ca + Cr)**. À vérifier avant de choisir les coûts.

**Exemple (illustratif, non retenu)** : Ca = 5, Cr = 1 → seuil sans examen ≈ 0,17 et condition Cm < 0,83. Avec Cm = 0,2 : accepter sous 0,04, refuser au-dessus de 0,80, examiner entre les deux. Ces seuils enverraient la majorité des demandes en examen, ce qui viole la contrainte « examen ≤ 20–25 % des demandes » : **les coûts doivent être ajustés (Cm plus élevé, ou Ca/Cr différents) jusqu'à respecter cette contrainte**, et la justification écrite ici. La capacité d'examen étant la contrainte principale, les coûts retenus en sont le reflet implicite ; le rapport le dit explicitement.

**À remplir**

| Hypothèse | Valeur retenue | Justification | Date |
|---|---|---|---|
| Ca | | | |
| Cr | | | |
| Cm | | | |
| Seuil `accept_below` | | | |
| Seuil `reject_from` | | | |
| Part d'examen manuel observée (CV train) | | | |
| Calibration vérifiée (Brier / courbe) | | | |

Les coûts sont des **hypothèses** : le rapport doit le dire, et indiquer que les seuils en découlent (`configs/thresholds.yaml`). Ces formules ne sont valables que si les probabilités sont calibrées (#14).

## 8. Annexe : schémas SQLite (à reprendre dans le contrat)

**Table `predictions`** : `request_id` (PK, uuid4) · `timestamp` · 21 colonnes de features (noms exacts du contrat) · `default_probability` · `decision` · `model_version`

**Table `feedback`** : `request_id` (PK, FK vers `predictions`) · `true_label` (0/1) · `timestamp`

Mode WAL activé ; volume Docker partagé entre l'API et le pipeline.

## 9. Fonctionnalités simulées ou limitées (à reprendre dans le rapport)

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

## 10. Points ouverts

- [ ] **#15 et #17** : calculer calibration, coûts, seuils, puis X, Y, tolérance et planchers (J2).
- [ ] Confirmer à deux toutes les lignes « À valider » et remplir Date et Justification.
- [ ] Mettre à jour le contrat d'interface : 21 features, section 9 (gate), schémas SQL (annexe), alias MLflow.
- [ ] Mettre à jour le tableau de répartition (alias à la place de Staging/Production).
- [ ] **J1** : fixer le backend MLflow (#36) et confirmer le contenu de la CI (#37).
- [ ] Faire valider le sujet par le professeur et archiver la preuve (#35).
- [ ] Produire le fichier d'audit avec `ID` (#38) et l'ajouter au contrat d'interface.
- [ ] (Optionnel) Un entraînement supplémentaire sans `AGE` ni `EDUCATION`, tracé dans MLflow, pour appuyer #7.

## 11. Historique des versions

| Version | Changements |
|---|---|
| v1 | Tableau initial de 25 propositions |
| v2 | Jeu de test fixe + CV sur train (#11) ; suppression de `class_weight` (#14) ; définition du positif (#16) ; planchers absolus dans la gate (#17) ; DVC retenu (#12) ; variables sensibles : `AGE` et `EDUCATION` gardées, `SEX` et `MARRIAGE` exclues (#6, #7) ; formule des seuils corrigée (section 7) ; deux règles d'alerte distinctes (#26) ; dérive en deux scénarios (#25) ; WSL2 et `make` (#30) ; README en français (#32) ; schémas SQL (annexe) |
| v3 | Dérive en trois scénarios, dont une vraie dégradation par concept drift (#25) ; fichier d'audit avec `ID` (#38, #4) ; schémas brut/nettoyé (#10) ; backend MLflow (#36) et CI (#37) ajoutés ; mise en production par alias comme mécanisme unique (#24) ; webhook minimal et nombre minimal de feedbacks (#26) ; capacité d'examen comme contrainte principale (#15, section 7) ; renvoi de section corrigé (#15) ; validation du sujet (#35) ; MD5 de DVC et SHA256 distinguées (#3, #12) |
