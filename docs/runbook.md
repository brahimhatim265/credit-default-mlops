# Runbook d'exploitation — Credit Default MLOps

Ce document est la référence opérationnelle. Les commandes sont exécutées à la racine du dépôt depuis Linux/WSL2 ; activer `.venv` pour les commandes Python manuelles. Les versions MLflow sont propres à chaque registre. Toutes les expérimentations de feedback et de dérive sont simulées.

## 0. Démarrage, arrêt et reprise

### Démarrage normal

```bash
make start
make status
curl -fsS http://localhost:8000/health
source .venv/bin/activate
```

Le démarrage initialise les fichiers locaux, installe les dépendances si nécessaire et démarre MLflow. Si le registre est neuf, il entraîne un candidat, impose la gate, le promeut vers staging et réalise une release après test de fumée ; si un modèle réel validé est déjà en production, il le réutilise sans réentraînement. Il lance ensuite les six services. Un registre intermédiaire incohérent ou un candidat rejeté doivent entraîner un arrêt explicite, jamais un contournement de la gate. Un staging absent est normal si une production valide existe.

### Secrets et préconditions

- Docker et Docker Compose v2 opérationnels ; Python 3.11, Make, Git, curl, sha256sum ; ports locaux disponibles.
- `make init-env` prépare `.env`, les répertoires de données et `monitoring/data/webhook-token.txt` avant les montages Docker. Ne jamais publier les secrets.
- Les paramètres de sécurité restent désactivés par défaut : `AUTO_ROLLBACK_ENABLED=false`, `TRUSTED_PRODUCTION_FEEDBACK=false`, `MONITORING_FEEDBACK_ENABLED=false` sur la production.
- Si le chemin du fichier de jeton est un répertoire créé par Docker, arrêter les services avant de le corriger. Vérifier son contenu avec `ls -ld monitoring/data/webhook-token.txt` ; si c’est un répertoire vide, le retirer avec `rmdir monitoring/data/webhook-token.txt` (adapter les droits après vérification si nécessaire), puis relancer `make init-env`. Ne pas supprimer un répertoire non vide sans sauvegarde ni diagnostic.

### Reprise après incident

| Symptôme | Diagnostic / action |
|---|---|
| Échec pip, DNS | Vérifier `getent hosts pypi.org` et `curl -I https://pypi.org/simple/` ; relancer après rétablissement du réseau. Ne pas modifier les versions au hasard. |
| Port occupé | Identifier le projet ou conteneur concerné avec `docker ps` et `make status` ; arrêter uniquement le service prévu. |
| MLflow indisponible | `curl -fsS http://localhost:5000/health`, logs du service mlflow. |
| Gate rejetée | Examiner `reports/gate_report.md` et les artefacts du run ; ne pas promouvoir. |
| API unhealthy / version incohérente | Examiner `/health`, les alias et `make api-logs` ; suspendre les opérations de release jusqu’à résolution. |
| Webhook indisponible | Vérifier le fichier du jeton et les logs de decision-webhook / alertmanager, sans imprimer le secret. |

```bash
docker compose -f docker/docker-compose.yml ps
docker compose -f docker/docker-compose.yml logs --tail=100 mlflow api decision-webhook alertmanager
```

Conserver les logs de l’échec avant toute relance. Après correction, réexécuter `make start` dans le même dépôt et vérifier les versions.

### Arrêt et redémarrage

```bash
make down
# Après redémarrage de Docker :
make start
```

Ne pas ajouter `-v` à `docker compose down` : les volumes du registre et du monitoring doivent être conservés, ainsi que les bases montées dans les dossiers locaux. Ne pas ouvrir la base SQLite de production directement depuis WSL ; utiliser les exports du conteneur.

### Validation isolée du démarrage

Pour tester un clone propre, utiliser un nouveau `COMPOSE_PROJECT_NAME` et des répertoires indépendants. Arrêter temporairement le projet initial (sans supprimer ses volumes), archiver son registre avant/après, puis restaurer ses services. Ne jamais supprimer un alias du registre habituel dans un test ; l’essai sans staging se fait uniquement dans le projet neuf isolé. Les traces de l’étape 15 sont indexées dans `evidence/matrix.md`.

## 1. Retour arrière du modèle

### Objectif

Restaurer la version précédente du modèle en cas de
dégradation confirmée des performances ou d'incident
lié à une nouvelle mise en production.

### Conditions de déclenchement

- Dégradation confirmée des performances du nouveau modèle.
- Incident de prédiction attribuable à la version déployée.
- Régression fonctionnelle après une mise en production.
- Décision manuelle documentée de l'opérateur.

Une dérive des données seule ne justifie pas automatiquement
un rollback. Elle peut nécessiter une analyse ou un
réentraînement du modèle.

### Préconditions

- Serveur MLflow disponible.
- API de production accessible.
- Alias production existant.
- Tag previous_production_version renseigné.
- Version précédente disponible dans le registre.
- ADMIN_TOKEN configuré.
- Aucun autre déploiement ni rejeu en cours.
- Cible précédente validée et non factice en exploitation ; la restauration du modèle factice n’est admise que dans l’ancienne démonstration académique.

### Vérification préalable

```bash
python -m scripts.rollback \
    --expected-current 4 \
    --reason "Vérification préalable" \
    --dry-run
```

La version 4 est un exemple et doit être remplacée par
la version actuellement concernée par l'incident.

### Exécution

```bash
python -m scripts.rollback \
    --expected-current 4 \
    --reason "Dégradation confirmée des performances"
```

### Vérifications après rollback

- Endpoint /health disponible.
- Version servie égale à la version restaurée.
- Alias production cohérent avec le service.
- Prédictions fonctionnelles.
- Alias staging inchangé par l’opération de rollback elle-même ; vérifier ensuite si le candidat dégradé doit être retiré du circuit de promotion.
- Historique SQLite conservé.
- Opération enregistrée dans `reports/release_log.md`.
- Vérifier le modèle restauré avec `python -m scripts.smoke_test --url http://localhost:8000 --alias production --expected-version <version_restaurée>` (remplacer le paramètre avant exécution).

Après un rollback lié à une dégradation confirmée, retirer l’alias staging de la version dégradée s’il la désigne encore et la marquer `rolled_back=true` avec un motif documenté (`rolled_back_reason`). Préserver les artefacts et le verdict historique de la gate. Cette mise en quarantaine est une opération de registre distincte du script de rollback ; `release.py` refuse désormais un candidat ainsi marqué. Dans le scénario de Brahim, v5 a été retirée de staging et v4 restaurée. Ne pas appliquer cette procédure de retrait au modèle valide restauré.

### En cas d'échec

Si le rechargement échoue, le script tente de rétablir
la version initialement en production.

Si cette récupération échoue également, l'opération
est journalisée avec ROLLBACK_RECOVERY_FAILED.

Une intervention manuelle est alors nécessaire :

1. Suspendre les nouvelles opérations de déploiement.
2. Vérifier les alias dans MLflow.
3. Vérifier la version réellement chargée via /health.
4. Examiner les logs du service.
5. Rétablir une version validée et cohérente avec le registre.

### Validation et limites

Le rollback manuel v4 → v1, suivi du redéploiement v1 → v4, a validé la réversibilité sur le registre de Brahim (`evidence/hamza/step10/`). Le retour vers le modèle factice n'est qu'une démonstration académique. La boucle de vie a ensuite démontré un retour v5 → v4, vers un modèle réel validé (`evidence/step9/rollback/`). Le chemin du rollback automatique est implémenté, soumis aux contrôles de la section 6, désactivé par défaut et testé avec des dépendances simulées ; aucun succès automatique réel n'est revendiqué.

## 2. Surveillance du service

### Indicateurs

| Indicateur | Seuil / condition | Décision |
|---|---|---|
| Disponibilité | `up=0` en production pendant 30 s | Vérifier les conteneurs et les logs |
| Latence p95 | > 200 ms | Diagnostic (repère indicatif Grafana) |
| Erreurs serveur | > 5 % | Diagnostic (repère indicatif Grafana) |
| Rappel sur feedback | < 0,56 | Examiner la baisse de performance |
| Brier sur feedback | > 0,20 | Examiner la qualité des probabilités |
| Nombre de feedbacks | Au moins 200 pour l'alerte de performance | Attendre un volume suffisant |
| Métriques indisponibles | availability = 0 | Vérifier la disponibilité et la provenance des labels |

Les seuils de latence et d'erreurs restent des repères exploratoires, pas des règles Prometheus d'alerte dédiées ni des SLA bancaires validés. L'alerte de performance demande un seuil franchi pendant une minute et des métriques disponibles sur la version active. L'alerte n'autorise pas à elle seule le rollback automatique (section 6).

Le diagnostic doit porter sur la version concernée et sur des données de monitoring distinctes des données ayant servi au réentraînement. La distinction avec le seuil de la quality gate est détaillée à la fin du document.

## 3. Détection de dérive des données par PSI

### Objectif

Détecter les changements de distribution des features
reçues par l'API par rapport aux données de référence.

### Configuration

- Fenêtre glissante : 500 dernières prédictions.
- Nombre minimal d'observations : 100.
- Epsilon : 1e-6.
- Fréquence de collecte : 15 secondes.
- Calcul séparé pour la version actuellement servie.

La distribution de référence est associée à une version
précise du modèle dans MLflow.

Les proportions brutes ne sont jamais modifiées dans l’artefact. Pour le calcul seulement, les proportions nulles sont régularisées avec epsilon puis renormalisées. Les 14 variables binned utilisent `np.searchsorted(edges, x, side="left")` : la borne supérieure appartient à la case de gauche. Les 7 catégorielles (PAY_1 à PAY_6 et EDUCATION) conservent toutes les valeurs légales de l’API, même non observées. Les données de référence et les entrées journalisées sont brutes (EDUCATION=0 reste dans sa case).

### Seuils de surveillance

| PSI | Niveau | Action |
|---|---|---|
| < 0,10 | Stable | Poursuivre la surveillance |
| 0,10 à < 0,25 | Modéré | Analyser la feature concernée |
| >= 0,25 | Significatif | Examiner la dérive et envisager un réentraînement |

Ces seuils constituent des heuristiques de surveillance
à confirmer selon le contexte métier et le volume de données.

### Conduite à tenir

En cas de dérive significative :

1. Identifier les features concernées.
2. Vérifier le nombre d'observations disponibles.
3. Vérifier la disponibilité de la référence.
4. Vérifier que les données concernent le modèle actif.
5. Examiner les changements de distribution.
6. Contrôler la qualité des données entrantes.
7. Examiner les performances sur les feedbacks disponibles.
8. Documenter la décision de suivi ou de réentraînement.

Une dérive des données seule ne déclenche pas de rollback
automatique.

### Données insuffisantes

Si la fenêtre contient moins de 100 prédictions, le PSI
n'est pas publié.

Si la référence est indisponible, aucune valeur de PSI
artificielle n'est produite.

Les métriques de disponibilité permettent de distinguer
ces situations d'une absence réelle de dérive.

### Simulations

Les scénarios data-stable et data comparent des données
d'entrée originales et volontairement modifiées.

Aucun faux feedback n'est injecté pendant ces scénarios.

Les références de test sont identifiées par la métrique
model_drift_reference_fixture.

## 4. Tableau de bord Grafana

### Objectif

Centraliser les indicateurs nécessaires au diagnostic
du service et à la prise de décision opérationnelle.

### Accès

Démarrer l’environnement avec `make start` ou, si le modèle est déjà prêt, `make init-env` puis `make monitoring-up`.

Accéder à Grafana sur http://localhost:3000.

Ouvrir le tableau de bord :

Credit Default MLOps — Monitoring.

### Sélection de l'environnement

Vérifier systématiquement le sélecteur Environnement
avant d'interpréter une métrique.

Une alerte issue d'un scénario de simulation ne constitue
pas un incident réel de production.

### Interprétation des indicateurs

| Indicateur | Condition | Décision |
|---|---|---|
| Disponibilité | up = 0 | Vérifier le conteneur et ses logs |
| Latence p95 | > 200 ms | Examiner les performances |
| Erreurs serveur | > 5 % | Diagnostiquer les erreurs |
| PSI | < 0,10 | Poursuivre la surveillance |
| PSI | Entre 0,10 et 0,25 exclu | Examiner la feature concernée |
| PSI | >= 0,25 | Investiguer un changement de distribution |
| Référence PSI | Indisponible | Vérifier l'artefact MLflow |
| Fenêtre PSI | < 100 observations | Attendre davantage de données |
| Performances | Indisponibles | Vérifier les feedbacks et leur provenance |

### Procédure de diagnostic

1. Vérifier la disponibilité du service.
2. Identifier la version active.
3. Examiner la latence et les erreurs.
4. Vérifier le volume des prédictions et des feedbacks.
5. Examiner les features présentant un PSI élevé.
6. Vérifier la provenance de la référence.
7. Examiner le rappel et le score de Brier.
8. Documenter la décision opérationnelle.

Une dérive des données seule ne justifie pas un rollback.

Les seuils opérationnels sont définis dans les sections 2 et 6 ; les alertes sont intégrées à Alertmanager.

### Reproductibilité

Les tableaux de bord et la source de données sont
provisionnés à partir des fichiers versionnés dans Git.

## 5. Webhook de décision

### Objectif

Transformer les notifications Alertmanager en décisions
opérationnelles explicites, persistantes et traçables.

### Réception des notifications

Le webhook est un service FastAPI indépendant du
service de prédiction.

Il reçoit les notifications Alertmanager sur la route
POST /alerts avec authentification Bearer.

Le token est stocké localement et n'est jamais
versionné dans Git. `make init-env` crée le fichier de jeton avant le démarrage.

### Décisions opérationnelles

| Alerte ou condition | Décision |
|---|---|
| HighDataDrift | INVESTIGATE_DRIFT |
| ServiceUnavailable | INVESTIGATE_SERVICE |
| ModelPerformanceDegraded (production) | Évaluation du rollback, puis décision motivée (par exemple ROLLBACK_DISABLED si désactivé) |
| ModelPerformanceDegraded (simulation) | ROLLBACK_REFUSED_SIMULATION |
| Alerte résolue | ALERT_RESOLVED |
| Notification répétée | DUPLICATE_IGNORED |
| Alerte inconnue | IGNORED |

### Journalisation

Les décisions sont enregistrées dans une base
SQLite distincte de la base de prédiction.

Chaque événement est identifié par son fingerprint,
sa date de démarrage et son statut.

Une contrainte d'unicité empêche l'exécution répétée
de la décision lors des renvois de notifications.

Le journal persiste après redémarrage du conteneur.

### Sécurité et limites

Les alertes provenant de l'environnement de simulation
ne peuvent pas modifier l'alias production.

Les décisions ne reposent pas directement sur le label
action fourni par une notification.

La dérive des données entraîne une investigation ou
une recommandation de réentraînement.

Le contrôleur de rollback automatique est disponible, mais désactivé par défaut. La réception d’une alerte n’autorise aucune modification sans satisfaire les conditions de la section 6.

Le transport HTTP et la gestion locale des secrets
sont réservés à l'environnement académique.

## 6. Rollback automatique contrôlé

### Objectif

Automatiser le retour arrière d'un modèle lorsque
la dégradation de ses performances est confirmée
et qu'une version précédente validée est disponible.

### Conditions de déclenchement

Le rollback automatique nécessite :

- L'activation explicite de AUTO_ROLLBACK_ENABLED.
- La confirmation de la provenance du feedback avec
  TRUSTED_PRODUCTION_FEEDBACK.
- Une alerte ModelPerformanceDegraded de production.
- Une alerte active et récente.
- La confirmation indépendante des métriques Prometheus.
- Au minimum 200 observations labellisées.
- Au minimum 30 labels positifs et 30 labels négatifs.
- Un rappel inférieur à 0,56.
- Un score de Brier supérieur à 0,20.
- Une version cohérente avec la production actuelle.
- Une cible précédente disponible, validée et non factice.

Les seuils complémentaires constituent des choix
expérimentaux de surveillance, non des seuils
statistiquement validés pour une production bancaire.

### Politique de décision

Les alertes de performance utilisent une condition OU
entre le rappel et le Brier.

L'autorisation d'un rollback automatique utilise une
condition ET, plus restrictive.

Une dérive des données seule ne peut pas déclencher
un rollback.

Les alertes issues des simulations sont refusées.

### Protection contre les répétitions

Une table SQLite rollback_attempts conserve chaque
tentative automatique autorisée.

Une seule tentative est autorisée par version.

Les tentatives STARTED ou FAILED non réconciliées
bloquent les nouvelles opérations automatiques.

### Procédure en cas d'échec

1. Maintenir ou désactiver le rollback automatique.
2. Vérifier la version réellement servie via GET /health.
3. Vérifier les alias dans MLflow.
4. Examiner le journal des décisions.
5. Examiner le journal de release du webhook.
6. Rétablir manuellement une situation cohérente.
7. Documenter la résolution avant toute réactivation.

Il ne faut pas supprimer le journal des tentatives
pour contourner une protection.

### Limites

Le rollback automatique est désactivé par défaut.

Les feedbacks simulés ne sont pas considérés comme
des feedbacks de production authentiques.

Le modèle factice ne constitue pas une cible
acceptable pour un rollback automatique.

Le chemin d'exécution automatique est testé avec
des services simulés dans les tests unitaires.

La réversibilité réelle du modèle a déjà été
démontrée à l'étape 10.

Les déploiements manuels et automatiques ne doivent
pas être exécutés simultanément.

Les opérations nécessitent une coordination de
l'opérateur en l'absence de verrou distribué partagé.

## 7. Scénarios de surveillance et de dérive

Les scénarios sont réalisés sur une instance dédiée
et une base SQLite distincte de la production.

Le lot `feedback_monitor.csv` est réservé à l’évaluation des performances du modèle en service. Créer une base isolée par scénario, suivre la procédure de simulation dans le README, activer `MONITORING_FEEDBACK_ENABLED=true` uniquement sur l’instance de simulation et vérifier son job dans Grafana. Les nouveaux journaux de réentraînement utilisent `feedback_retrain` ; `feedback_train` est un ancien nom compatible. Exporter uniquement depuis le conteneur de la simulation et archiver son CSV et son journal de rejeu avant de passer au scénario suivant.

### Scénario 1 : population nominale

Sélection reproductible de 500 observations avec
les variables et labels historiques inchangés.

Ce scénario constitue la référence de comparaison.

### Scénario 2 : changement de population

Sélection sans remplacement de 500 observations,
avec surreprésentation des clients présentant
des retards de paiement importants.

La proportion cible est de 60 %.

Les variables et labels historiques sont conservés.

Les effets attendus concernent la distribution
des décisions, des scores et le taux de défaut
observé.

Une modification de la population ne signifie
pas automatiquement une dégradation du modèle.

### Scénario 3 : concept drift simulé

Rejeu des mêmes observations que dans le scénario
nominal, avec inversion artificielle des labels.

Une inversion de 100 % est utilisée pour un
test de résistance volontairement extrême.

Les variables d'entrée et les scores restent
inchangés.

Le PSI seul ne permet donc pas de détecter cette
dégradation simulée.

Le rappel et le score de Brier permettent
d'observer la dégradation des performances.

### Décisions opérationnelles

Une alerte de performance issue de la simulation
entraîne la décision ROLLBACK_REFUSED_SIMULATION.

Aucune modification de l'alias production n'est
autorisée à partir de feedbacks simulés.

Les données modifiées sont exclues du réentraînement nominal. Un candidat volontairement dégradé issu du lot de suivi a été entraîné dans la démonstration distincte de Brahim ; il a été rejeté sans mise en production (voir rapport §9).

### Preuves

Les résultats mesurés sont disponibles dans :

evidence/hamza/step14/scenarios/

### Traitement des alertes et décisions opérationnelles

Les règles sont évaluées par Prometheus, transmises par Alertmanager, puis authentifiées et journalisées par le webhook. Les conditions et actions de service sont décrites en section 2, celles du PSI en section 3, les décisions du webhook en section 5 et les contrôles cumulatifs de rollback en section 6. Ne jamais interpréter une alerte issue de la simulation comme une autorisation d'intervention sur la production.

La référence PSI employée dans les trois scénarios ci-dessous est celle du modèle réel v2 du registre local de Hamza (référence d'entraînement, `model_drift_reference_fixture=0`), et non la fixture utilisée pour certains tests techniques de l'étape 12.

### Résultats des scénarios de surveillance

| Indicateur | Stable | Population | Concept |
|---|---:|---:|---:|
| Nombre de feedbacks | 500 | 500 | 500 |
| Version du modèle | 2 | 2 | 2 |
| PSI maximal | 0,048819 | 0,201775 | 0,048819 |
| Rappel | 78,05 % | 87,35 % | 28,65 % |
| Brier | 0,136381 | 0,162924 | 0,587331 |
| Taux d'acceptation | 59,20 % | 40,20 % | 59,20 % |
| Taux de revue | 25,20 % | 28,40 % | 25,20 % |
| Taux de refus | 15,60 % | 31,40 % | 15,60 % |
| Taux de défaut observé | 24,60 % | 33,20 % | 75,40 % |

Le scénario stable respecte les seuils opérationnels.

Le scénario de population présente une dérive modérée
des variables liées aux retards de paiement, sans
violation des seuils de performance.

Le scénario de concept drift provoque une dégradation
importante du rappel et du score de Brier, alors que
les distributions des variables et des décisions
restent identiques au scénario stable.

Une alerte ModelPerformanceDegraded provenant de
l'instance de simulation est reçue par le webhook.
La décision ROLLBACK_REFUSED_SIMULATION est enregistrée.

Aucune tentative de rollback automatique n'est enregistrée.
La version 2 reste en production et l’API reste disponible sur le registre de Hamza. Les preuves sont `comparison.md`, `performance_decisions.json`, `final_production_health.json` et `final_registry.txt` sous `evidence/hamza/step14/scenarios/`. Une notification étiquetée production a aussi reçu `ROLLBACK_DISABLED` ; son origine expérimentale n’étant pas établie, elle ne démontre pas un incident de production réel.

### Limites et précautions

- Le concept drift est simulé par inversion intégrale
  des labels. Il s'agit d'un scénario volontairement
  extrême destiné à valider le dispositif de surveillance.

- Les scénarios sont exécutés sur des instances isolées
  et ne constituent pas du feedback réel de production.

- Le chemin nominal du rollback automatique est couvert
  par des tests avec des dépendances simulées.

- Un rollback manuel réel a été démontré séparément
  lors de l'étape 10.

- Le rollback automatique réel vers une version
  antérieure validée et non factice n'a pas été
  démontré lors de cette expérimentation.

- Un verrou distribué entre les opérations manuelles
  et automatiques n'est pas implémenté. Leur exécution
  concurrente doit être évitée.

- Le dispositif constitue une démonstration MLOps
  académique et non un système bancaire prêt à être
  utilisé pour des décisions réelles de crédit.

## Distinction entre quality gate et seuils opérationnels

Le rappel minimal de la quality gate est fixé à 0,68
pour l'acceptation des nouveaux modèles.

Le dispositif de monitoring conserve un seuil d'alerte
critique à 0,56 pour le rappel et à 0,20 pour le score
de Brier.

Cette distinction permet de séparer les exigences
d'acceptation d'un nouveau modèle de la détection
d'une dégradation importante en exploitation.

Une valeur de rappel comprise entre 0,56 et 0,68
constitue une zone de vigilance nécessitant un suivi
des performances, sans déclenchement automatique
d'une alerte sur le seul critère du rappel.

Ces seuils opérationnels constituent un choix
expérimental du projet et ne résultent pas
d'une validation sur des données réelles de production.

Le rollback automatique reste soumis à des conditions
cumulatives supplémentaires et est désactivé par défaut.
