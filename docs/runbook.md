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