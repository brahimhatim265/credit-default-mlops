# Étape 9 : scénarios de la boucle de vie

> **Le feedback est SIMULÉ** (décisions #23, #25). Les labels viennent du jeu de données, pas de clients réels.
> Règles : le jeu de test fixe n'est jamais mélangé au feedback ; un seul essai par scénario (#62) ;
> aucune valeur de `configs/` n'est changée pour faire passer ou rejeter un candidat.

## Avant de commencer (une seule fois)

1. A : `make pipeline-force`, puis commiter `dvc.lock` et les rapports régénérés (`train.py`, `model_card.py` et `gate.yaml` ont changé). Ensuite `dvc status` doit dire « up to date ».
2. B : pour chaque scénario, une instance isolée (port 8002) avec **sa propre base**, vide avant le rejeu. Un lot rejoué deux fois donne des `request_id` en double et A bloque.

## Scénario 1 : promotion

1. **B** : rejeu du lot de réentraînement.
   `python -m scripts.replay_feedback --input data/processed/feedback_retrain.csv --batch feedback_train --url http://localhost:8002 --output-dir data/feedback/promotion`
2. **B** : `make export-feedback FEEDBACK_CONTAINER=<conteneur du scénario> FEEDBACK_OUTPUT=data/feedback/promotion/feedback.csv` (à compléter par B si le nom du conteneur diffère).
3. **A** : `make feedback-csv SCENARIO=promotion`, `make retrain-set SCENARIO=promotion`, `make retrain-cv SCENARIO=promotion`, `make retrain SCENARIO=promotion`.
4. **A** : si la gate passe, `make promote SCENARIO=promotion` (version en `staging`, jamais en `production`).
5. **B** : test de fumée sur `staging`, puis `release.py`.
6. **A** : `python -m scripts.show_registry --expect production=<N> --expect previous_production_version@<N>=<ancienne>`, `python -m scripts.check_model_contract --alias production`, `python -m scripts.verify_integration --expect-alias production --expect-version <N>`.

## Scénario 2 : candidat dégradé, rejeté

1. **B** : `python -m scripts.simulate_drift --scenario concept --input data/processed/feedback_retrain.csv --fraction <F> --output-dir data/feedback/degraded` (le journal est écrit dans `data/feedback/degraded/<scénario>/<run_id>/` avec le lot `feedback_monitor`), puis export comme ci-dessus vers `data/feedback/degraded/feedback.csv`.
2. **A** : `make feedback-csv SCENARIO=degraded`, `make retrain-set SCENARIO=degraded BATCH_LABELS=feedback_monitor`.
3. **A** : `make retrain-cv SCENARIO=degraded` **avant** la gate. Si la dégradation est trop faible, on règle `--fraction` (paramètre de démonstration), jamais la gate.
4. **A** : `make retrain SCENARIO=degraded` (un seul essai). Un rejet est le résultat attendu.
5. Preuves : `python -m scripts.show_registry --expect versions=<N> --expect production=<N_prod>` (rien n'a été enregistré), ligne « rejetée » dans `reports/acceptance_log.md`, ligne dans `decisions/decisions.md`.

Remarque : `simulate_drift` inverse une fraction **aléatoire** de labels (défaut 0.40, graine 42), pas seulement des clients à faible risque.

## Scénario 3 : alerte et rollback manuel

Le webhook de B refuse un rollback issu d'une simulation (#65). Séquence :

1. **B** : rejeu `feedback_monitor` avec le scénario de concept ; l'alerte se déclenche.
2. **B + étudiant** : décision journalisée (alerte → décision).
3. **B** : `rollback.py` à la main (à compléter par B avec la commande exacte).
4. **A** : `python -m scripts.show_registry --expect production=<version précédente>`, `python -m scripts.check_model_contract --alias production`, `python -m scripts.verify_integration --expect-alias production --expect-version <version précédente>`.
5. **A** : `python -m scripts.feedback_metrics --published "<V>:count=<n>,recall=<x>,brier=<y>"` avec les valeurs publiées par B (`model_feedback_count`, `model_recall_feedback`, `model_brier_feedback`).
6. Décrire l'état final de `staging` et de la version laissée par B.

## Archivage

Un dossier par scénario dans `evidence/step9/<scénario>/` : CSV exporté, journal de rejeu, sorties des commandes, captures (« à ajouter »). Écrire « feedback simulé » dans chaque rapport.
