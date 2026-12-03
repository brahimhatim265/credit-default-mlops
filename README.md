# credit-default-mlops
## Données

- Jeu de données : UCI « Default of Credit Card Clients » (Yeh, 30 000 clients, Taïwan, 2005), licence CC BY 4.0. Source : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (téléchargé le 2026-12-02).
- Fichier brut `data/raw/default of credit card clients.xls`, versionné dans Git et **non modifié**. SHA256 : `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (vérifiable avec `cd data/raw && sha256sum -c SHA256SUMS`).
- Citation : Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the predictive accuracy of probabilistic estimates of default of credit card clients.* Expert Systems with Applications, 36(2), 2473-2480.
- Détails des colonnes et pièges connus : `docs/data_dictionary.md`. Préparation : `make pipeline`.
