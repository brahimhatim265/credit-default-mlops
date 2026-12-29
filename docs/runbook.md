# Runbook d'exploitation — Credit Default MLOps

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
- Alias staging inchangé.
- Historique SQLite conservé.
- Opération enregistrée dans reports/release_log.md.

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

### Limites

Le rollback est déclenché manuellement à ce stade.

Les seuils de performance, le volume minimal de feedbacks
et l'automatisation du déclenchement seront définis lors
de l'intégration du monitoring et d'Alertmanager.

La restauration du modèle factice est réservée à la
démonstration académique de la réversibilité.

## 2. Surveillance du service

### Indicateurs

| Indicateur | Seuil proposé | Décision |
|---|---|---|
| Disponibilité | up = 0 | Vérifier les conteneurs et les logs |
| Latence p95 | Supérieure à 200 ms | Examiner les performances |
| Erreurs serveur | Taux supérieur à 5 % | Diagnostiquer les erreurs |
| Recall sur feedback | À calibrer | Examiner une baisse de performance |
| Brier sur feedback | À calibrer | Examiner la qualité des probabilités |
| Nombre de feedbacks | Minimum à fixer | Attendre un volume suffisant |
| Métriques indisponibles | availability = 0 | Vérifier la disponibilité et la provenance des labels |

Les seuils de latence et d'erreurs sont des propositions
initiales à confirmer lors des scénarios de charge.

Une dégradation des performances ne déclenche pas encore
de rollback automatique.

Le diagnostic doit être effectué sur la version concernée
et sur des données de monitoring distinctes des données
ayant servi au réentraînement.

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

Les proportions brutes ne sont jamais modifiées.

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

Démarrer l'environnement avec make monitoring-up.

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

Le seuil de déclenchement d'une alerte de performance
et le volume minimal de feedbacks seront définis avant
l'intégration d'Alertmanager.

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
versionné dans Git.

### Décisions opérationnelles

| Alerte ou condition | Décision |
|---|---|
| HighDataDrift | INVESTIGATE_DRIFT |
| ServiceUnavailable | INVESTIGATE_SERVICE |
| ModelPerformanceDegraded (production) | EVALUATE_ROLLBACK |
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

À ce stade, le rollback automatique n'est pas encore
activé.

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

Le lot feedback_monitor.csv est réservé à
l'évaluation des performances du modèle en service.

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

Les données modifiées sont exclues du pipeline
de réentraînement.

### Preuves

Les résultats mesurés sont disponibles dans :

evidence/hamza/step14/scenarios/

### Traitement des alertes et décisions opérationnelles

Les alertes sont évaluées par Prometheus, transmises à
Alertmanager, puis envoyées au service decision-webhook.

Le webhook authentifie les notifications, identifie leur
origine, applique les règles de décision et journalise
les résultats dans une base SQLite.

Le traitement est idempotent : une notification déjà
traitée ne déclenche pas une nouvelle action.

| Alerte | Condition principale | Action |
|---|---|---|
| ServiceUnavailable | Service de production indisponible | Investigation du service |
| HighDataDrift | PSI supérieur ou égal à 0,25 avec un échantillon suffisant | Investigation des données |
| ModelPerformanceDegraded | Rappel inférieur à 0,56 ou Brier supérieur à 0,20 | Investigation des performances |
| Alerte résolue | Retour à un état normal | Journalisation de la résolution |

Une alerte ne constitue pas à elle seule une autorisation
de rollback.

### Conditions du rollback automatique

Le rollback automatique est soumis à des conditions
cumulatives plus strictes que les seuils d'alerte :

- activation explicite du rollback automatique ;
- autorisation explicite du feedback de production ;
- origine de l'alerte correspondant au service de production ;
- existence d'une alerte de performance active ;
- disponibilité de métriques récentes ;
- au moins 200 feedbacks exploitables ;
- au moins 30 observations positives et 30 négatives ;
- rappel inférieur à 0,56 ET score de Brier supérieur à 0,20 ;
- cohérence entre la version surveillée et la version
  réellement servie ;
- existence d'une version précédente validée,
  disponible et non factice ;
- absence de tentative de rollback déjà enregistrée
  pour la version concernée.

Si une condition n'est pas satisfaite, le rollback
est refusé et le motif est journalisé.

Les alertes provenant des instances de simulation
ne sont jamais autorisées à modifier la production.

Par défaut, le rollback automatique et l'utilisation
du feedback de production sont désactivés.

### Résultats des scénarios de surveillance

| Indicateur | Stable | Population | Concept |
|---|---:|---:|---:|
| Nombre de feedbacks | 500 | 500 | 500 |
| Version du modèle | 2 | 2 | 2 |
| PSI maximal | 0,048819 | 0,201775 | 0,048819 |
| Rappel | 78,05 % | 87,35 % | 28,65 % |
| Brier | 0,136381 | 0,162924 | 0,587331 |
| Taux d'acceptation | 59,20 % | 40,20 % | 59,20 % |
| Taux de refus | 15,60 % | 31,40 % | 15,60 % |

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
La version 2 reste en production et l'API reste disponible.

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