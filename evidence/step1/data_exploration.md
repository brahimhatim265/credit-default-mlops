# Exploration des données

Généré par `python -m pipelines.explore` sur `default of credit card clients.xls` (SHA256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`).

## Forme et valeurs manquantes
- Lignes : 30000, colonnes : 25
- Valeurs manquantes (total) : 0

## Doublons
- `ID` en double : 0
- Lignes identiques à une ligne précédente sur toutes les colonnes hors `ID` : 35

## Cible `default`
|   default |   lignes |
|----------:|---------:|
|         0 |    23364 |
|         1 |     6636 |

Taux de défaut : 22.1200%

## EDUCATION
|   EDUCATION |   lignes |
|------------:|---------:|
|           0 |       14 |
|           1 |    10585 |
|           2 |    14030 |
|           3 |     4917 |
|           4 |      123 |
|           5 |      280 |
|           6 |       51 |

## MARRIAGE
|   MARRIAGE |   lignes |
|-----------:|---------:|
|          0 |       54 |
|          1 |    13659 |
|          2 |    15964 |
|          3 |      323 |

## SEX
|   SEX |   lignes |
|------:|---------:|
|     1 |    11888 |
|     2 |    18112 |

## PAY_1 à PAY_6 (nombre de lignes par valeur)
|    |   PAY_1 |   PAY_2 |   PAY_3 |   PAY_4 |   PAY_5 |   PAY_6 |
|---:|--------:|--------:|--------:|--------:|--------:|--------:|
| -2 |    2759 |    3782 |    4085 |    4348 |    4546 |    4895 |
| -1 |    5686 |    6050 |    5938 |    5687 |    5539 |    5740 |
|  0 |   14737 |   15730 |   15764 |   16455 |   16947 |   16286 |
|  1 |    3688 |      28 |       4 |       2 |       0 |       0 |
|  2 |    2667 |    3927 |    3819 |    3159 |    2626 |    2766 |
|  3 |     322 |     326 |     240 |     180 |     178 |     184 |
|  4 |      76 |      99 |      76 |      69 |      84 |      49 |
|  5 |      26 |      25 |      21 |      35 |      17 |      13 |
|  6 |      11 |      12 |      23 |       5 |       4 |      19 |
|  7 |       9 |      20 |      27 |      58 |      58 |      46 |
|  8 |      19 |       1 |       3 |       2 |       1 |       2 |

## Minimum et maximum de chaque variable
|           |     min |              max |
|:----------|--------:|-----------------:|
| ID        |       1 |  30000           |
| SEX       |       1 |      2           |
| MARRIAGE  |       0 |      3           |
| LIMIT_BAL |   10000 |      1e+06       |
| AGE       |      21 |     79           |
| EDUCATION |       0 |      6           |
| PAY_1     |      -2 |      8           |
| PAY_2     |      -2 |      8           |
| PAY_3     |      -2 |      8           |
| PAY_4     |      -2 |      8           |
| PAY_5     |      -2 |      8           |
| PAY_6     |      -2 |      8           |
| BILL_AMT1 | -165580 | 964511           |
| BILL_AMT2 |  -69777 | 983931           |
| BILL_AMT3 | -157264 |      1.66409e+06 |
| BILL_AMT4 | -170000 | 891586           |
| BILL_AMT5 |  -81334 | 927171           |
| BILL_AMT6 | -339603 | 961664           |
| PAY_AMT1  |       0 | 873552           |
| PAY_AMT2  |       0 |      1.68426e+06 |
| PAY_AMT3  |       0 | 896040           |
| PAY_AMT4  |       0 | 621000           |
| PAY_AMT5  |       0 | 426529           |
| PAY_AMT6  |       0 | 528666           |
| default   |       0 |      1           |

## BILL_AMT négatifs (légitimes, non rejetés)
|           |   lignes négatives |
|:----------|-------------------:|
| BILL_AMT1 |                590 |
| BILL_AMT2 |                669 |
| BILL_AMT3 |                655 |
| BILL_AMT4 |                675 |
| BILL_AMT5 |                655 |
| BILL_AMT6 |                688 |
