# Comparaison des scénarios de monitoring

| Indicateur | Stable | Population | Concept drift |
|---|---:|---:|---:|
| Version du modèle | 2 | 2 | 2 |
| Nombre de feedbacks | 500 | 500 | 500 |
| Taux de défaut observé | 24.60% | 33.20% | 75.40% |
| Rappel | 78.05% | 87.35% | 28.65% |
| Score de Brier | 0.136381 | 0.162924 | 0.587331 |
| Taux d'acceptation | 59.20% | 40.20% | 59.20% |
| Taux de revue | 25.20% | 28.40% | 25.20% |
| Taux de refus | 15.60% | 31.40% | 15.60% |

## PSI par scénario

| Feature | Stable | Population | Concept drift |
|---|---:|---:|---:|
| AGE | 0.009565 | 0.007693 | 0.009565 |
| BILL_AMT1 | 0.021946 | 0.048943 | 0.021946 |
| BILL_AMT2 | 0.020091 | 0.049928 | 0.020091 |
| BILL_AMT3 | 0.042014 | 0.041027 | 0.042014 |
| BILL_AMT4 | 0.025412 | 0.037775 | 0.025412 |
| BILL_AMT5 | 0.010781 | 0.044416 | 0.010781 |
| BILL_AMT6 | 0.010319 | 0.037358 | 0.010319 |
| EDUCATION | 0.008780 | 0.057552 | 0.008780 |
| LIMIT_BAL | 0.019650 | 0.036739 | 0.019650 |
| PAY_1 | 0.016221 | 0.186342 | 0.016221 |
| PAY_2 | 0.034855 | 0.201775 | 0.034855 |
| PAY_3 | 0.020926 | 0.152884 | 0.020926 |
| PAY_4 | 0.015637 | 0.121223 | 0.015637 |
| PAY_5 | 0.010698 | 0.093841 | 0.010698 |
| PAY_6 | 0.014790 | 0.107122 | 0.014790 |
| PAY_AMT1 | 0.015366 | 0.040033 | 0.015366 |
| PAY_AMT2 | 0.015224 | 0.012627 | 0.015224 |
| PAY_AMT3 | 0.031503 | 0.037919 | 0.031503 |
| PAY_AMT4 | 0.048819 | 0.033432 | 0.048819 |
| PAY_AMT5 | 0.007245 | 0.008828 | 0.007245 |
| PAY_AMT6 | 0.014744 | 0.010040 | 0.014744 |

## Vérifications

- Écart maximal de PSI stable/concept : 0.00000000
- Même distribution des décisions : OK
- Même distribution des features : OK
- Évolution du rappel : 78.05% → 28.65%
- Évolution du Brier : 0.136381 → 0.587331
- Dégradation des performances observée : OUI

COMPARISON COMPLETED
