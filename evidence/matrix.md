# Matrice des preuves

| Exigence | Fichier | Commande | Résultat attendu | Capture |
|---|---|---|---|---|
| Fichier brut conforme à sa SHA256 (#3, #39) | `evidence/step1/sha256sum_check.txt`, `evidence/step1/SHA256SUMS.txt` | `cd data/raw && sha256sum -c SHA256SUMS` | `OK` | `evidence/step1/sha256sum_check.txt` |
| Pipeline DVC reproductible (#12) | `evidence/step1/dvc_repro_1.txt`, `dvc.lock` (copie : `evidence/step1/dvc.lock.txt`) | `make pipeline` | l'étape `prepare` s'exécute | `evidence/step1/dvc_repro_1.txt` |
| Seconde exécution sans recalcul (#12) | `evidence/step1/dvc_repro_2.txt` | `make pipeline` (2e fois) | `Stage 'prepare' didn't change, skipping` | `evidence/step1/dvc_repro_2.txt` |
| Tests de données (schémas, prétraitement, audit, SHA256) (#9, #10, #38) | `evidence/step1/make_test_data.txt` | `make test-data` | tous les tests réussis | `evidence/step1/make_test_data.txt` |
| Fichiers invalides rejetés avec un message clair (#10) | `evidence/step1/reject_invalid_credit.txt`, `tests/fixtures/invalid_credit*.csv` | `python -m pipelines.prepare --raw tests/fixtures/invalid_credit.csv …` | code de sortie 1, colonnes fautives citées, rien écrit | à ajouter (capture d'écran) |
| Arrêt sur SHA256 incorrecte (#39) | `evidence/step1/reject_wrong_sha256.txt` | `python -m pipelines.prepare --raw <copie altérée> --sums <SHA256SUMS>` | `SHA256 mismatch`, code de sortie 1 | à ajouter (capture d'écran) |
| Exploration des données (#10) | `reports/data_exploration.md` (copie : `evidence/step1/data_exploration.md`) | `python -m pipelines.explore` | 30 000 lignes, 22,12 % de défauts, doublons et valeurs non documentées | `evidence/step1/data_exploration.md` |
| Dictionnaire de données et provenance (#3, #39) | `docs/data_dictionary.md` | lecture | provenance, colonnes, pièges | — |
