# Dictionnaire de données — Credit Default Model

> Fichier : `docs/data_dictionary.md` · Étape 1 · Propriétaire : **A** (données).
> Références : décisions #3, #4, #8, #9, #10, #38, #39 ; `docs/contract_api.md` §2 ; `docs/contract_model.md`.
> Les chiffres ci-dessous viennent de `reports/data_exploration.md` (généré par `python -m pipelines.explore` sur le fichier brut).

## 1. Provenance

| Élément | Valeur |
|---|---|
| Jeu de données | UCI « Default of Credit Card Clients » (30 000 clients, Taïwan, 2005) |
| Page officielle | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Fichier brut | `data/raw/default of credit card clients.xls` (fichier d'origine de l'archive zip UCI, **non modifié, non converti**) |
| Date de téléchargement | 2026-12-02 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| SHA256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (aussi dans `data/raw/SHA256SUMS`) |
| Citation (article) | Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the predictive accuracy of probabilistic estimates of default of credit card clients.* Expert Systems with Applications, 36(2), 2473-2480. |
| Citation (jeu de données) | Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H |

Le fichier brut est versionné dans Git (décision #39) ; l'étape `prepare` s'arrête si sa SHA256 ne correspond pas à `SHA256SUMS`. Limite : avec des données volumineuses, on utiliserait un stockage distant DVC ; ce choix est proportionné à un fichier de 5,5 Mo.

## 2. Format du fichier brut (constaté)

Fichier Excel `.xls`, **deux lignes d'en-tête** : la première ligne contient `X1 … X23, Y` (la cellule de `ID` est vide), la deuxième contient les vrais noms (`ID, LIMIT_BAL, SEX, …, PAY_0, …, default payment next month`). Les données commencent à la troisième ligne : 30 000 lignes, 25 colonnes. L'étape `prepare` gère cette double ligne dans la mémoire, sans toucher au fichier.

## 3. Colonnes

Types après `prepare` : `float64` pour `LIMIT_BAL`, `BILL_AMT*`, `PAY_AMT*` ; `int64` pour les autres. L'ordre canonique des 21 variables du modèle est celui du contrat d'API.

| Nom d'origine | Nom dans le projet | Type | Plage valide (schéma brut) | Rôle | Valeurs non documentées et traitement |
|---|---|---|---|---|---|
| `ID` | `ID` | int | unique | retirée des variables ; conservée dans `prepared.csv` (hors entrées) et dans le fichier d'audit pour les jointures | aucune |
| `X1` `LIMIT_BAL` | `LIMIT_BAL` | float | > 0 | feature | aucune (min 10 000, max 1 000 000) |
| `X2` `SEX` | `SEX` | int | 1 ou 2 | **audit** (variable protégée, jamais envoyée à l'API ni stockée en base) | aucune |
| `X3` `EDUCATION` | `EDUCATION` | int | 0 à 6 | feature | 0 (14 lignes), 5 (280), 6 (51) non documentés. **Valeur brute conservée** dans les données ; le remplacement par 4 (« autre ») est fait par `clean_education` dans le prétraitement du modèle (décision #9) |
| `X4` `MARRIAGE` | `MARRIAGE` | int | 0 à 3 | **audit** (variable protégée) | 0 (54 lignes) non documenté, toléré. Le remplacement 0 → 3 sera appliqué **par l'audit d'équité** (étape 7), jamais pour le modèle ; le fichier d'audit garde la valeur brute |
| `X5` `AGE` | `AGE` | int | 18 à 100 | feature | aucune (min 21, max 79) |
| `X6` `PAY_0` | **`PAY_1`** | int | -2 à 8 | feature | renommée (décision #8). Voir §4 |
| `X7` à `X11` `PAY_2` … `PAY_6` | `PAY_2` … `PAY_6` | int | -2 à 8 | feature | Voir §4 |
| `X12` à `X17` `BILL_AMT1` … `BILL_AMT6` | idem | float | aucun minimum ; sanité ±10⁷ | feature | **valeurs négatives légitimes** (590 à 688 lignes par colonne) : jamais rejetées |
| `X18` à `X23` `PAY_AMT1` … `PAY_AMT6` | idem | float | ≥ 0 | feature | aucune |
| `Y` `default payment next month` | **`default`** | int | 0 ou 1 | **cible** (1 = défaut, 22,12 % des lignes) | aucune |

Les 21 variables du modèle, dans l'ordre : `LIMIT_BAL, AGE, EDUCATION, PAY_1…PAY_6, BILL_AMT1…BILL_AMT6, PAY_AMT1…PAY_AMT6`. `SEX` et `MARRIAGE` ne sont pas dans `data/processed/prepared.csv` ; elles sont dans `data/audit/audit_columns.csv` avec `ID, AGE, EDUCATION` (décision #38).

## 4. Signification de `PAY_*` (statut de remboursement)

`PAY_1` est le statut de septembre 2005, `PAY_2` août, … `PAY_6` avril 2005. D'après la description officielle UCI, `-1` signifie « payé à temps », et les valeurs de 1 à 8 indiquent un retard de paiement du nombre de mois correspondant (la page mentionne aussi 9 pour neuf mois ou plus ; **aucune valeur 9 n'apparaît dans le fichier**).

**Ambiguïté signalée, non interprétée :** la description UCI ne documente ni la valeur `0` ni la valeur `-2`, pourtant très fréquentes dans le fichier (par exemple pour `PAY_1` : 14 737 lignes à 0 et 2 759 lignes à -2). Par ailleurs le tableau de variables de la page UCI nomme les colonnes de façon incohérente avec la description (`PAY_0`, `PAY_2`, `PAY_3`, …). Décision (#9) : **`0` et `-2` sont conservés tels quels**, acceptés par le schéma (plage -2 à 8) et documentés ici ; on ne leur attribue pas de signification dans ce projet.

## 5. Pièges connus

- `PAY_0` (UCI) devient `PAY_1` partout après `prepare` ; ne jamais mélanger les deux noms.
- `EDUCATION` 0, 5, 6 : acceptés par le schéma brut, refusés par le schéma nettoyé ; nettoyés par `clean_education` (une seule implémentation, `common/preprocessing.py`).
- `MARRIAGE` 0 : audit uniquement.
- `PAY_*` à -2 et 0 : conservés, signification non documentée par UCI.
- `BILL_AMT` négatifs : légitimes.
- **Doublons de contenu** : 35 lignes sont identiques à une ligne précédente sur toutes les colonnes hors `ID`. Les `ID` sont tous uniques (règle bloquante). Les doublons de contenu sont conservés et signalés par un avertissement (voir la décision correspondante dans `decisions/decisions.md`).
- **Pas de date par ligne** : le fichier ne contient aucune date par client (seulement des mois relatifs dans les colonnes `PAY_*`, `BILL_AMT*`, `PAY_AMT*`). Un split temporel est donc impossible.
- Format Excel `.xls` : lecture avec `xlrd`. pandas 3 signale que ce moteur est déprécié (avertissement `Pandas4Warning`) ; les versions étant verrouillées dans `requirements.txt`, ce n'est pas bloquant.
