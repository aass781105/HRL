# Insertion Optimization Results

Runtime is solver-only wall time in milliseconds; audit and PPO initial scheduling are excluded.
All methods optimize 0.5 MK + 0.5 TD. Old assignments/order stay fixed.

| Group | Method | N | MK | TD | Time ms |
|---|---|---:|---:|---:|---:|
| all | beam3_screen12 | 60 | 1696.13 | 1302.44 | 302.32 |
| all | fast_all | 60 | 1701.22 | 1308.38 | 666.05 |
| all | legacy_all | 60 | 1701.22 | 1308.38 | 1769.10 |
| all | multistart | 60 | 1693.50 | 1242.77 | 281.04 |
| all | screen12 | 60 | 1699.97 | 1363.08 | 99.21 |
| all | screen12_look | 60 | 1701.33 | 1364.57 | 102.29 |
| urgent | beam3_screen12 | 30 | 1699.43 | 1800.32 | 296.22 |
| urgent | fast_all | 30 | 1692.97 | 1768.41 | 700.97 |
| urgent | legacy_all | 30 | 1692.97 | 1768.41 | 1893.01 |
| urgent | multistart | 30 | 1693.40 | 1686.63 | 278.17 |
| urgent | screen12 | 30 | 1695.17 | 1793.74 | 99.16 |
| urgent | screen12_look | 30 | 1697.67 | 1812.48 | 101.04 |
| normal | beam3_screen12 | 30 | 1692.83 | 804.56 | 308.42 |
| normal | fast_all | 30 | 1709.47 | 848.35 | 631.13 |
| normal | legacy_all | 30 | 1709.47 | 848.35 | 1645.20 |
| normal | multistart | 30 | 1693.60 | 798.92 | 283.90 |
| normal | screen12 | 30 | 1704.77 | 932.43 | 99.25 |
| normal | screen12_look | 30 | 1705.00 | 916.66 | 103.54 |
| new1 | beam3_screen12 | 20 | 1622.25 | 427.14 | 87.90 |
| new1 | fast_all | 20 | 1627.45 | 456.79 | 189.31 |
| new1 | legacy_all | 20 | 1627.45 | 456.79 | 493.92 |
| new1 | multistart | 20 | 1622.30 | 439.00 | 32.40 |
| new1 | screen12 | 20 | 1628.20 | 453.25 | 31.37 |
| new1 | screen12_look | 20 | 1622.30 | 439.00 | 32.28 |
| new3 | beam3_screen12 | 20 | 1716.30 | 1468.03 | 292.71 |
| new3 | fast_all | 20 | 1719.35 | 1489.42 | 708.22 |
| new3 | legacy_all | 20 | 1719.35 | 1489.42 | 1928.02 |
| new3 | multistart | 20 | 1704.35 | 1354.23 | 276.62 |
| new3 | screen12 | 20 | 1706.40 | 1492.24 | 100.06 |
| new3 | screen12_look | 20 | 1711.85 | 1471.46 | 101.45 |
| new5 | beam3_screen12 | 20 | 1749.85 | 2012.15 | 526.35 |
| new5 | fast_all | 20 | 1756.85 | 1978.93 | 1100.63 |
| new5 | legacy_all | 20 | 1756.85 | 1978.93 | 2885.38 |
| new5 | multistart | 20 | 1753.85 | 1935.09 | 534.10 |
| new5 | screen12 | 20 | 1765.30 | 2143.76 | 166.19 |
| new5 | screen12_look | 20 | 1769.85 | 2183.25 | 173.13 |

## TD / Runtime Pareto Frontier

multistart, screen12

These are aggregate tradeoffs, not proof of superiority on every case.

## Paired TD Differences vs Legacy All Slots

| Method | Pairs | Better / Equal / Worse | Mean TD delta |
|---|---:|---|---:|
| beam3_screen12 | 60 | [33, 12, 15] | -5.94 |
| fast_all | 60 | [0, 60, 0] | 0.00 |
| legacy_all | 60 | [0, 60, 0] | 0.00 |
| multistart | 60 | [30, 15, 15] | -65.61 |
| screen12 | 60 | [20, 23, 17] | 54.70 |
| screen12_look | 60 | [25, 16, 19] | 56.19 |
