# Joint Insertion Variants Benchmark

Input: `analysis_results\insertion_joint_variants\20260907_152106\comparison.csv`

## Overall

| Method | MK mean | TD mean | Objective mean | Runtime ms | Win/Tie/Loss vs original |
|---|---:|---:|---:|---:|---:|
| original | 1705.38 | 920.68 | 1313.03 | 698.3 | 0/0/0 |
| suffix_beam3 | 1699.04 | 890.30 | 1294.67 | 2496.2 | 13/11/0 |
| suffix_beam5 | 1698.00 | 890.30 | 1294.15 | 2905.6 | 14/10/0 |
| suffix_beam7 | 1698.00 | 888.79 | 1293.39 | 3324.2 | 15/9/0 |
| restricted_alns | 1696.79 | 888.96 | 1292.87 | 6593.0 | 12/12/0 |

The win/tie/loss columns compare per-case objective against the original method. The original row is reported as 0/0/0.

## By Insert Count and Due Class

| New jobs | Due | Method | MK mean | TD mean | Objective mean | Runtime ms |
|---:|---|---|---:|---:|---:|---:|
| 1 | normal | original | 1644.25 | 230.44 | 937.35 | 105.7 |
| 1 | normal | suffix_beam3 | 1644.25 | 230.44 | 937.35 | 549.5 |
| 1 | normal | suffix_beam5 | 1638.00 | 230.44 | 934.22 | 669.8 |
| 1 | normal | suffix_beam7 | 1638.00 | 230.44 | 934.22 | 744.1 |
| 1 | normal | restricted_alns | 1644.25 | 230.44 | 937.35 | 3161.0 |
| 1 | urgent | original | 1650.75 | 541.96 | 1096.36 | 111.3 |
| 1 | urgent | suffix_beam3 | 1648.00 | 530.33 | 1089.16 | 558.2 |
| 1 | urgent | suffix_beam5 | 1648.00 | 530.33 | 1089.16 | 662.1 |
| 1 | urgent | suffix_beam7 | 1648.00 | 530.33 | 1089.16 | 766.0 |
| 1 | urgent | restricted_alns | 1650.75 | 541.96 | 1096.36 | 3233.9 |
| 3 | normal | original | 1717.00 | 678.89 | 1197.95 | 782.3 |
| 3 | normal | suffix_beam3 | 1708.00 | 612.17 | 1160.08 | 2657.6 |
| 3 | normal | suffix_beam5 | 1708.00 | 612.17 | 1160.08 | 3144.2 |
| 3 | normal | suffix_beam7 | 1708.00 | 612.17 | 1160.08 | 3622.0 |
| 3 | normal | restricted_alns | 1704.25 | 592.99 | 1148.62 | 9941.4 |
| 3 | urgent | original | 1716.25 | 1624.11 | 1670.18 | 816.4 |
| 3 | urgent | suffix_beam3 | 1715.50 | 1621.36 | 1668.43 | 2804.2 |
| 3 | urgent | suffix_beam5 | 1715.50 | 1621.36 | 1668.43 | 3345.9 |
| 3 | urgent | suffix_beam7 | 1715.50 | 1615.10 | 1665.30 | 3902.5 |
| 3 | urgent | restricted_alns | 1712.00 | 1623.08 | 1667.54 | 9935.4 |
| 5 | normal | original | 1763.25 | 596.94 | 1180.09 | 1122.0 |
| 5 | normal | suffix_beam3 | 1743.00 | 582.54 | 1162.77 | 3885.4 |
| 5 | normal | suffix_beam5 | 1743.00 | 582.54 | 1162.77 | 4447.4 |
| 5 | normal | suffix_beam7 | 1743.00 | 582.54 | 1162.77 | 5079.4 |
| 5 | normal | restricted_alns | 1743.00 | 574.93 | 1158.97 | 6533.4 |
| 5 | urgent | original | 1740.75 | 1851.71 | 1796.23 | 1251.9 |
| 5 | urgent | suffix_beam3 | 1735.50 | 1764.94 | 1750.22 | 4522.0 |
| 5 | urgent | suffix_beam5 | 1735.50 | 1764.94 | 1750.22 | 5164.3 |
| 5 | urgent | suffix_beam7 | 1735.50 | 1762.14 | 1748.82 | 5830.9 |
| 5 | urgent | restricted_alns | 1726.50 | 1770.35 | 1748.42 | 6752.6 |

## Interpretation

- `suffix_beam5` searches all legal insertion slots while jointly rebuilding a bounded suffix of new jobs.
- `whole_job_beam5` jointly rebuilds all new jobs but does not necessarily improve the incumbent when the search horizon is limited.
- `two_job_beam3` is a cheaper local coordination variant.
- `regret2` prioritizes the job with the largest gap between its best and second-best insertion options; it falls back to the original solution if its partial construction cannot improve it.
- `restricted_alns` performs bounded destroy/repair on new jobs and is capped by the configured extra search time.

The runtime values include the complete method call for each case, so they are wall-clock comparisons rather than only scoring costs.
