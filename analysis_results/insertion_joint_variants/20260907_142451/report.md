# Joint Insertion Variants Benchmark

Input: `analysis_results\insertion_joint_variants\20260907_142451\comparison.csv`

## Overall

| Method | MK mean | TD mean | Objective mean | Runtime ms | Win/Tie/Loss vs original |
|---|---:|---:|---:|---:|---:|
| original | 1705.38 | 920.68 | 1313.03 | 715.8 | 0/0/0 |
| suffix_beam5 | 1698.00 | 890.30 | 1294.15 | 2992.7 | 14/10/0 |
| whole_job_beam5 | 1699.33 | 895.01 | 1297.17 | 2536.0 | 13/11/0 |
| two_job_beam3 | 1701.38 | 901.60 | 1301.49 | 3107.5 | 9/15/0 |
| regret2 | 1703.71 | 910.53 | 1307.12 | 1884.3 | 7/17/0 |
| restricted_alns | 1696.79 | 888.96 | 1292.87 | 6642.5 | 12/12/0 |

The win/tie/loss columns compare per-case objective against the original method. The original row is reported as 0/0/0.

## By Insert Count and Due Class

| New jobs | Due | Method | MK mean | TD mean | Objective mean | Runtime ms |
|---:|---|---|---:|---:|---:|---:|
| 1 | normal | original | 1644.25 | 230.44 | 937.35 | 107.8 |
| 1 | normal | suffix_beam5 | 1638.00 | 230.44 | 934.22 | 661.2 |
| 1 | normal | whole_job_beam5 | 1638.00 | 230.44 | 934.22 | 545.2 |
| 1 | normal | two_job_beam3 | 1644.25 | 230.44 | 937.35 | 391.3 |
| 1 | normal | regret2 | 1644.25 | 230.44 | 937.35 | 320.9 |
| 1 | normal | restricted_alns | 1644.25 | 230.44 | 937.35 | 3245.1 |
| 1 | urgent | original | 1650.75 | 541.96 | 1096.36 | 113.1 |
| 1 | urgent | suffix_beam5 | 1648.00 | 530.33 | 1089.16 | 691.7 |
| 1 | urgent | whole_job_beam5 | 1650.75 | 541.96 | 1096.36 | 572.2 |
| 1 | urgent | two_job_beam3 | 1650.75 | 541.96 | 1096.36 | 394.7 |
| 1 | urgent | regret2 | 1650.75 | 541.96 | 1096.36 | 323.3 |
| 1 | urgent | restricted_alns | 1650.75 | 541.96 | 1096.36 | 3344.2 |
| 3 | normal | original | 1717.00 | 678.89 | 1197.95 | 816.9 |
| 3 | normal | suffix_beam5 | 1708.00 | 612.17 | 1160.08 | 3262.3 |
| 3 | normal | whole_job_beam5 | 1708.50 | 620.53 | 1164.52 | 2680.2 |
| 3 | normal | two_job_beam3 | 1718.00 | 662.89 | 1190.45 | 2961.3 |
| 3 | normal | regret2 | 1717.00 | 678.89 | 1197.95 | 1984.1 |
| 3 | normal | restricted_alns | 1704.25 | 592.99 | 1148.62 | 9922.3 |
| 3 | urgent | original | 1716.25 | 1624.11 | 1670.18 | 817.9 |
| 3 | urgent | suffix_beam5 | 1715.50 | 1621.36 | 1668.43 | 3431.7 |
| 3 | urgent | whole_job_beam5 | 1715.50 | 1621.36 | 1668.43 | 2956.9 |
| 3 | urgent | two_job_beam3 | 1715.50 | 1621.86 | 1668.68 | 3101.3 |
| 3 | urgent | regret2 | 1715.50 | 1621.86 | 1668.68 | 2118.4 |
| 3 | urgent | restricted_alns | 1712.00 | 1623.08 | 1667.54 | 9932.6 |
| 5 | normal | original | 1763.25 | 596.94 | 1180.09 | 1161.4 |
| 5 | normal | suffix_beam5 | 1743.00 | 582.54 | 1162.77 | 4635.9 |
| 5 | normal | whole_job_beam5 | 1747.75 | 582.54 | 1165.15 | 3927.3 |
| 5 | normal | two_job_beam3 | 1742.50 | 582.54 | 1162.52 | 5492.9 |
| 5 | normal | regret2 | 1758.00 | 583.04 | 1170.52 | 3190.8 |
| 5 | normal | restricted_alns | 1743.00 | 574.93 | 1158.97 | 6564.4 |
| 5 | urgent | original | 1740.75 | 1851.71 | 1796.23 | 1277.6 |
| 5 | urgent | suffix_beam5 | 1735.50 | 1764.94 | 1750.22 | 5273.3 |
| 5 | urgent | whole_job_beam5 | 1735.50 | 1773.19 | 1754.35 | 4533.9 |
| 5 | urgent | two_job_beam3 | 1737.25 | 1769.89 | 1753.57 | 6303.2 |
| 5 | urgent | regret2 | 1736.75 | 1807.00 | 1771.87 | 3368.2 |
| 5 | urgent | restricted_alns | 1726.50 | 1770.35 | 1748.42 | 6846.3 |

## Interpretation

- `suffix_beam5` searches all legal insertion slots while jointly rebuilding a bounded suffix of new jobs.
- `whole_job_beam5` jointly rebuilds all new jobs but does not necessarily improve the incumbent when the search horizon is limited.
- `two_job_beam3` is a cheaper local coordination variant.
- `regret2` prioritizes the job with the largest gap between its best and second-best insertion options; it falls back to the original solution if its partial construction cannot improve it.
- `restricted_alns` performs bounded destroy/repair on new jobs and is capped by the configured extra search time.

The runtime values include the complete method call for each case, so they are wall-clock comparisons rather than only scoring costs.
