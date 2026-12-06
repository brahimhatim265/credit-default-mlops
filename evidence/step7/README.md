# Preuves de l'étape 7 (à produire avec de vraies sorties)

Aucune sortie n'est inventée : chaque fichier ci-dessous est la sortie réelle de la commande indiquée,
lancée dans `~/credit-default-mlops` avec `.venv` activé et MLflow démarré (`make mlflow-up`).

| Fichier | Commande |
|---|---|
| `make_audit_output.txt` | `make audit 2>&1 \| tee evidence/step7/make_audit_output.txt` |
| `make_model_card_output.txt` | `make model-card 2>&1 \| tee evidence/step7/make_model_card_output.txt` |
| `fairness_report.md`, `fairness_table.csv`, `model_card.md` | `cp reports/fairness_report.md reports/fairness_table.csv reports/model_card.md evidence/step7/` |
| `promote_refuses_without_card.txt` | `python -m scripts.promote --model-card /tmp/absent.md 2>&1 \| tee evidence/step7/promote_refuses_without_card.txt` (sur un run accepté non encore enregistré) |
| `registry_download_card.txt` | téléchargement de `models:/credit_default_model@staging/model_card.md` et de `.../reference_distribution.json` dans un processus neuf (voir `docs/reference_distribution_format.md`) |
| `git_diff_configs.txt` | `git diff main -- configs/ params.yaml 2>&1 \| tee evidence/step7/git_diff_configs.txt` (vide attendu) |
| `make_test_output.txt` | `make lint test-data test-model 2>&1 \| tee evidence/step7/make_test_output.txt` |
| Capture d'écran (à ajouter) | `http://localhost:5000` : artefact du modèle de la nouvelle version avec `model_card.md` visible |
