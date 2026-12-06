# credit-default-mlops
## Données

- Jeu de données : UCI « Default of Credit Card Clients » (Yeh, 30 000 clients, Taïwan, 2005), licence CC BY 4.0. Source : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (téléchargé le 2026-12-02).
- Fichier brut `data/raw/default of credit card clients.xls`, versionné dans Git et **non modifié**. SHA256 : `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (vérifiable avec `cd data/raw && sha256sum -c SHA256SUMS`).
- Citation : Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the predictive accuracy of probabilistic estimates of default of credit card clients.* Expert Systems with Applications, 36(2), 2473-2480.
- Détails des colonnes et pièges connus : `docs/data_dictionary.md`. Préparation : `make pipeline`.

## Données et pipeline

Section de la personne A (données, pipeline, modèle, registre). Les commandes se lancent depuis la racine du dépôt.

**Prérequis.** WSL2 (Ubuntu), Docker (MLflow tourne dans un conteneur, `docker compose`), Python 3.11. Dépendances : un seul `requirements.txt` verrouillé.

**Installation et MLflow.**
```bash
make setup && source .venv/bin/activate   # environnement virtuel + dépendances
make mlflow-up                             # serveur MLflow sur http://localhost:5000
```

**Lancer le pipeline.** `make pipeline` vérifie que MLflow répond, lance `dvc repro` (DVC ne recalcule que les étapes dont une entrée a changé), puis affiche le verdict de la quality gate. La commande se termine en erreur (code 1) si le candidat est rejeté : le pipeline est alors allé jusqu'au bout et c'est le candidat qui est refusé. `make pipeline-force` relance toutes les étapes (nouveau candidat).

| Étape DVC | Entrées principales | Sorties |
|---|---|---|
| `prepare` | fichier brut `data/raw/*.xls` (SHA256 vérifiée) | `data/processed/prepared.csv`, `data/audit/audit_columns.csv` |
| `split` | `prepared.csv` | `train.csv`, `test.csv`, `feedback_retrain.csv`, `feedback_monitor.csv` |
| `reference` | `train.csv` | `data/processed/reference_distribution.json` (distribution de référence de la dérive) |
| `train` | `train.csv`, `params.yaml`, `reference_distribution.json` | un run MLflow (expérience `credit-default`), `reports/train_metrics.json` (métriques `cv_*` out-of-fold), `reports/last_train_run.json` (identifiant du run, non versionné) |
| `gate` | le run, `test.csv`, `configs/gate.yaml` | `reports/gate_metrics.json` (verdict et métriques sur le test), `reports/gate_report.json` et `.md` |

Le jeu de test n'est lu que par la gate, une seule fois par candidat. Le modèle final se règle dans `params.yaml` (`train.model_type`) ; il a été choisi sur le train seulement (`make compare-models`, rapport `reports/model_comparison.md`, décision #5 du journal).

**Graines.** Toutes les graines valent 42 : découpage des données, validation croisée, modèles (`random_state`) et bootstrap de la comparaison des modèles. Deux exécutions complètes avec les mêmes données donnent les mêmes métriques (`reports/train_metrics.json` et `reports/gate_metrics.json`).

**Où sont les rapports (`reports/`).** `model_comparison.md` (choix du modèle), `threshold_report.md` (coûts, seuils, zones), `calibration_report.md`, `gate_report.md` (verdict de la gate), `acceptance_log.md` (journal des promotions). Le format du fichier de référence de la dérive, à l'usage de la personne B, est dans `docs/reference_distribution_format.md`.

**Promouvoir un candidat.** `make promote` prend le dernier candidat entraîné. Si la gate l'a déjà évalué (étape DVC `gate`), son verdict est réutilisé après vérification ; un candidat rejeté ou un verdict incohérent est refusé. Un candidat accepté est enregistré dans le registre (`credit_default_model`) avec l'alias `staging`. L'alias `production` n'est jamais modifié par ce script.

**Registre.** Le registre MLflow est celui du serveur local (`http://localhost:5000`). Chaque version enregistrée à partir de l'étape 6 contient `reference_distribution.json` dans le dossier de son modèle (voir `docs/reference_distribution_format.md` pour le téléchargement par alias).

**Les trois démos** (décrites à l'étape 5, voir `scripts/demo.py`) : `make demo-nominal` (un candidat valide atteint `staging`), `make demo-fail-data` (un fichier invalide arrête le pipeline avant tout entraînement), `make demo-fail-gate` (un candidat volontairement mauvais est rejeté par la gate).

**Limites connues.**
- Le feedback est simulé (rejeu du lot de 15 %), il ne vient pas de vrais clients.
- Le registre MLflow est local à chaque machine : un autre clone ne voit pas les versions enregistrées ici.
- Les valeurs de la gate ont été fixées avec la régression logistique (étape 4) ; elles n'ont pas été modifiées pour le modèle final.
- La gate n'évalue jamais deux fois le même candidat : après un changement de `gate.py` ou de `configs/gate.yaml`, il faut `make pipeline-force`.
- Tant que la version en `production` est le modèle factice, la condition 1 de la gate (comparaison avec la production) est sautée.
- Les versions 1 et 2 du registre, enregistrées avant l'étape 6, n'ont pas le fichier de référence.

