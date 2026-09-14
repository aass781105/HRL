# Insertion Optimization Experiment Report

## Protocol

- Initial jobs: 50; new jobs: 1 / 3 / 5; urgent k in [-1, 1], normal k in [1, 3].
- Cut fraction: uniform 10%-80%. Same deterministic paired cases as the historical benchmark.
- Objective unchanged: 0.5 MK + 0.5 TD. Thus a local objective improvement can trade a small TD increase for MK.
- Fixed old machine assignment and relative order; started operations frozen; future old operations never advanced.
- Wall times exclude case generation, file output and correctness audit. No concurrent benchmark processes launched.
- Results retain only complete 60-case development or 30-case holdout sweeps per method, latest version per split.
- Each completed run has source snapshots, model hash, candidate differential audit and final backbone checks.
- Development seeds 1-10 were used for method design; holdout seeds 11-15 are not used for tuning.

## Aggregate Results

| Split | Method | Cases | MK | TD | Mean ms | P90 ms | Source |
|---|---|---:|---:|---:|---:|---:|---|
| development | beam3_screen12 | 60 | 1696.13 | 1302.44 | 302.32 | 550.22 | 20260906_204802 |
| development | beam_local | 60 | 1683.58 | 1180.24 | 490.95 | 911.90 | 20260906_205228 |
| development | fast_all | 60 | 1701.22 | 1308.38 | 666.05 | 1425.57 | 20260906_204802 |
| development | frontier2 | 60 | 1697.23 | 1216.18 | 1284.67 | 3693.13 | 20260906_220839 |
| development | inc_all | 60 | 1701.22 | 1308.38 | 193.36 | 488.10 | 20260906_220839 |
| development | inc_beam3 | 60 | 1699.70 | 1285.30 | 683.08 | 1571.94 | 20260906_220534 |
| development | inc_beam3_look | 60 | 1698.00 | 1241.90 | 779.44 | 1874.92 | 20260906_220534 |
| development | inc_dual_local | 60 | 1685.30 | 1160.86 | 610.51 | 1381.10 | 20260906_220839 |
| development | inc_multistart_local | 60 | 1682.47 | 1105.45 | 1006.96 | 2552.92 | 20260906_220839 |
| development | legacy_all | 60 | 1701.22 | 1308.38 | 1769.10 | 3711.01 | 20260906_204802 |
| development | multistart | 60 | 1693.50 | 1242.77 | 281.04 | 560.40 | 20260906_204802 |
| development | portfolio | 60 | 1688.95 | 1211.08 | 672.81 | 1246.14 | 20260906_205228 |
| development | portfolio_escape | 60 | 1683.48 | 1149.12 | 947.62 | 1587.20 | 20260906_205228 |
| development | portfolio_local | 60 | 1679.37 | 1124.25 | 867.44 | 1610.21 | 20260906_205228 |
| development | screen12 | 60 | 1699.97 | 1363.08 | 99.21 | 169.38 | 20260906_204802 |
| development | screen12_look | 60 | 1701.33 | 1364.57 | 102.29 | 178.21 | 20260906_204802 |
| development | screen_local | 60 | 1682.52 | 1189.04 | 287.34 | 534.72 | 20260906_205228 |
| holdout | inc_all | 30 | 1717.97 | 1330.57 | 111.23 | 240.82 | 20260906_221349 |
| holdout | inc_multistart_local | 30 | 1696.50 | 1175.73 | 690.21 | 1338.38 | 20260906_221349 |
| holdout | legacy_all | 30 | 1717.97 | 1330.57 | 1557.57 | 2877.49 | 20260906_221349 |
| holdout | portfolio_local | 30 | 1695.07 | 1166.75 | 828.51 | 1490.26 | 20260906_221349 |
| holdout | screen_local | 30 | 1698.53 | 1195.74 | 285.30 | 514.98 | 20260906_221349 |

## Paired Differences

| Split | Method | TD better / equal / worse | Mean TD delta | Objective worse cases |
|---|---|---|---:|---:|
| development | beam3_screen12 | [33, 12, 15] | -5.94 | 16 |
| development | beam_local | [41, 12, 7] | -128.14 | 6 |
| development | fast_all | [0, 60, 0] | 0.00 | 0 |
| development | frontier2 | [35, 13, 12] | -92.20 | 13 |
| development | inc_all | [0, 60, 0] | 0.00 | 0 |
| development | inc_beam3 | [24, 30, 6] | -23.09 | 7 |
| development | inc_beam3_look | [33, 19, 8] | -66.49 | 9 |
| development | inc_dual_local | [44, 16, 0] | -147.52 | 0 |
| development | inc_multistart_local | [44, 16, 0] | -202.94 | 0 |
| development | legacy_all | [0, 60, 0] | 0.00 | 0 |
| development | multistart | [30, 15, 15] | -65.61 | 15 |
| development | portfolio | [37, 13, 10] | -97.30 | 9 |
| development | portfolio_escape | [42, 13, 5] | -159.26 | 6 |
| development | portfolio_local | [42, 13, 5] | -184.13 | 5 |
| development | screen12 | [20, 23, 17] | 54.70 | 22 |
| development | screen12_look | [25, 16, 19] | 56.19 | 22 |
| development | screen_local | [38, 14, 8] | -119.34 | 8 |
| holdout | inc_all | [0, 30, 0] | 0.00 | 0 |
| holdout | inc_multistart_local | [21, 9, 0] | -154.84 | 0 |
| holdout | legacy_all | [0, 30, 0] | 0.00 | 0 |
| holdout | portfolio_local | [22, 8, 0] | -163.82 | 0 |
| holdout | screen_local | [21, 9, 0] | -134.83 | 0 |

## Due and Insert Count

| Split | Due | New jobs | Method | MK | TD | ms |
|---|---|---:|---|---:|---:|---:|
| development | urgent | 1 | beam3_screen12 | 1633.00 | 560.58 | 88.49 |
| development | urgent | 3 | beam3_screen12 | 1715.40 | 1907.49 | 287.78 |
| development | urgent | 5 | beam3_screen12 | 1749.90 | 2932.87 | 512.39 |
| development | normal | 1 | beam3_screen12 | 1611.50 | 293.69 | 87.31 |
| development | normal | 3 | beam3_screen12 | 1717.20 | 1028.56 | 297.63 |
| development | normal | 5 | beam3_screen12 | 1749.80 | 1091.43 | 540.32 |
| development | urgent | 1 | beam_local | 1633.00 | 559.98 | 118.05 |
| development | urgent | 3 | beam_local | 1705.20 | 1749.48 | 483.28 |
| development | urgent | 5 | beam_local | 1735.80 | 2670.96 | 860.53 |
| development | normal | 1 | beam_local | 1606.10 | 292.25 | 121.46 |
| development | normal | 3 | beam_local | 1693.50 | 857.28 | 473.58 |
| development | normal | 5 | beam_local | 1727.90 | 951.48 | 888.79 |
| development | urgent | 1 | fast_all | 1627.60 | 577.22 | 207.46 |
| development | urgent | 3 | fast_all | 1709.90 | 1918.08 | 738.58 |
| development | urgent | 5 | fast_all | 1741.40 | 2809.94 | 1156.87 |
| development | normal | 1 | fast_all | 1627.30 | 336.37 | 171.15 |
| development | normal | 3 | fast_all | 1728.80 | 1060.77 | 677.85 |
| development | normal | 5 | fast_all | 1772.30 | 1147.92 | 1044.39 |
| development | urgent | 1 | frontier2 | 1627.20 | 571.12 | 127.92 |
| development | urgent | 3 | frontier2 | 1710.40 | 1813.26 | 1183.96 |
| development | urgent | 5 | frontier2 | 1757.80 | 2698.99 | 2779.60 |
| development | normal | 1 | frontier2 | 1613.70 | 291.79 | 83.91 |
| development | normal | 3 | frontier2 | 1705.50 | 877.93 | 1116.44 |
| development | normal | 5 | frontier2 | 1768.80 | 1044.03 | 2416.20 |
| development | urgent | 1 | inc_all | 1627.60 | 577.22 | 52.21 |
| development | urgent | 3 | inc_all | 1709.90 | 1918.08 | 234.54 |
| development | urgent | 5 | inc_all | 1741.40 | 2809.94 | 333.15 |
| development | normal | 1 | inc_all | 1627.30 | 336.37 | 41.61 |
| development | normal | 3 | inc_all | 1728.80 | 1060.77 | 200.08 |
| development | normal | 5 | inc_all | 1772.30 | 1147.92 | 298.56 |
| development | urgent | 1 | inc_beam3 | 1630.80 | 563.82 | 174.91 |
| development | urgent | 3 | inc_beam3 | 1706.70 | 1894.84 | 798.89 |
| development | urgent | 5 | inc_beam3 | 1746.90 | 2830.21 | 1216.28 |
| development | normal | 1 | inc_beam3 | 1620.00 | 325.76 | 125.18 |
| development | normal | 3 | inc_beam3 | 1727.20 | 974.40 | 755.18 |
| development | normal | 5 | inc_beam3 | 1766.60 | 1122.75 | 1028.01 |
| development | urgent | 1 | inc_beam3_look | 1633.00 | 560.58 | 182.69 |
| development | urgent | 3 | inc_beam3_look | 1710.40 | 1879.81 | 876.70 |
| development | urgent | 5 | inc_beam3_look | 1747.10 | 2779.39 | 1408.90 |
| development | normal | 1 | inc_beam3_look | 1613.70 | 291.79 | 153.79 |
| development | normal | 3 | inc_beam3_look | 1718.50 | 973.39 | 815.17 |
| development | normal | 5 | inc_beam3_look | 1765.30 | 966.43 | 1239.36 |
| development | urgent | 1 | inc_dual_local | 1627.20 | 570.52 | 145.04 |
| development | urgent | 3 | inc_dual_local | 1701.30 | 1771.20 | 664.35 |
| development | urgent | 5 | inc_dual_local | 1731.20 | 2599.28 | 1078.28 |
| development | normal | 1 | inc_dual_local | 1609.20 | 291.79 | 141.89 |
| development | normal | 3 | inc_dual_local | 1692.10 | 846.25 | 641.21 |
| development | normal | 5 | inc_dual_local | 1750.80 | 886.15 | 992.29 |
| development | urgent | 1 | inc_multistart_local | 1627.20 | 570.52 | 141.86 |
| development | urgent | 3 | inc_multistart_local | 1700.30 | 1652.61 | 1076.17 |
| development | urgent | 5 | inc_multistart_local | 1732.20 | 2457.01 | 1927.08 |
| development | normal | 1 | inc_multistart_local | 1609.20 | 291.79 | 141.52 |
| development | normal | 3 | inc_multistart_local | 1684.90 | 823.48 | 1033.85 |
| development | normal | 5 | inc_multistart_local | 1741.00 | 837.27 | 1721.29 |
| development | urgent | 1 | legacy_all | 1627.60 | 577.22 | 541.36 |
| development | urgent | 3 | legacy_all | 1709.90 | 1918.08 | 2022.81 |
| development | urgent | 5 | legacy_all | 1741.40 | 2809.94 | 3114.85 |
| development | normal | 1 | legacy_all | 1627.30 | 336.37 | 446.48 |
| development | normal | 3 | legacy_all | 1728.80 | 1060.77 | 1833.22 |
| development | normal | 5 | legacy_all | 1772.30 | 1147.92 | 2655.90 |
| development | urgent | 1 | multistart | 1625.60 | 575.72 | 32.52 |
| development | urgent | 3 | multistart | 1705.80 | 1745.71 | 273.35 |
| development | urgent | 5 | multistart | 1748.80 | 2738.46 | 528.65 |
| development | normal | 1 | multistart | 1619.00 | 302.28 | 32.28 |
| development | normal | 3 | multistart | 1702.90 | 962.75 | 279.88 |
| development | normal | 5 | multistart | 1758.90 | 1131.72 | 539.55 |
| development | urgent | 1 | portfolio | 1633.00 | 559.98 | 152.60 |
| development | urgent | 3 | portfolio | 1704.10 | 1742.30 | 663.54 |
| development | urgent | 5 | portfolio | 1747.40 | 2721.24 | 1204.13 |
| development | normal | 1 | portfolio | 1611.50 | 293.69 | 149.38 |
| development | normal | 3 | portfolio | 1692.70 | 918.32 | 664.22 |
| development | normal | 5 | portfolio | 1745.00 | 1030.98 | 1202.97 |
| development | urgent | 1 | portfolio_escape | 1633.00 | 559.98 | 344.93 |
| development | urgent | 3 | portfolio_escape | 1700.60 | 1666.05 | 967.44 |
| development | urgent | 5 | portfolio_escape | 1733.90 | 2542.79 | 1564.68 |
| development | normal | 1 | portfolio_escape | 1611.50 | 293.69 | 337.04 |
| development | normal | 3 | portfolio_escape | 1683.70 | 851.59 | 958.74 |
| development | normal | 5 | portfolio_escape | 1738.20 | 980.60 | 1512.87 |
| development | urgent | 1 | portfolio_local | 1633.00 | 559.98 | 183.81 |
| development | urgent | 3 | portfolio_local | 1699.00 | 1648.27 | 828.68 |
| development | urgent | 5 | portfolio_local | 1731.30 | 2520.57 | 1566.98 |
| development | normal | 1 | portfolio_local | 1606.10 | 292.25 | 182.30 |
| development | normal | 3 | portfolio_local | 1677.20 | 797.93 | 827.58 |
| development | normal | 5 | portfolio_local | 1729.60 | 926.49 | 1615.31 |
| development | urgent | 1 | screen12 | 1629.60 | 575.42 | 31.82 |
| development | urgent | 3 | screen12 | 1711.90 | 1935.49 | 97.00 |
| development | urgent | 5 | screen12 | 1744.00 | 2870.32 | 168.65 |
| development | normal | 1 | screen12 | 1626.80 | 331.09 | 30.92 |
| development | normal | 3 | screen12 | 1700.90 | 1048.98 | 103.11 |
| development | normal | 5 | screen12 | 1786.60 | 1417.20 | 163.73 |
| development | urgent | 1 | screen12_look | 1625.60 | 575.72 | 32.68 |
| development | urgent | 3 | screen12_look | 1714.50 | 1898.60 | 99.42 |
| development | urgent | 5 | screen12_look | 1752.90 | 2963.13 | 171.02 |
| development | normal | 1 | screen12_look | 1619.00 | 302.28 | 31.87 |
| development | normal | 3 | screen12_look | 1709.20 | 1044.33 | 103.48 |
| development | normal | 5 | screen12_look | 1786.80 | 1403.37 | 175.25 |
| development | urgent | 1 | screen_local | 1625.20 | 573.12 | 71.15 |
| development | urgent | 3 | screen_local | 1706.90 | 1759.21 | 275.08 |
| development | urgent | 5 | screen_local | 1729.70 | 2610.98 | 523.07 |
| development | normal | 1 | screen_local | 1609.20 | 291.65 | 73.09 |
| development | normal | 3 | screen_local | 1684.30 | 845.88 | 263.37 |
| development | normal | 5 | screen_local | 1739.80 | 1053.42 | 518.30 |
| holdout | urgent | 1 | inc_all | 1649.60 | 746.08 | 32.22 |
| holdout | urgent | 3 | inc_all | 1693.60 | 2123.57 | 188.34 |
| holdout | urgent | 5 | inc_all | 1812.40 | 2249.84 | 136.14 |
| holdout | normal | 1 | inc_all | 1653.20 | 525.92 | 27.79 |
| holdout | normal | 3 | inc_all | 1688.00 | 1165.72 | 167.26 |
| holdout | normal | 5 | inc_all | 1811.00 | 1172.29 | 115.61 |
| holdout | urgent | 1 | inc_multistart_local | 1649.00 | 738.48 | 110.26 |
| holdout | urgent | 3 | inc_multistart_local | 1680.00 | 1853.87 | 1034.17 |
| holdout | urgent | 5 | inc_multistart_local | 1768.60 | 1905.80 | 984.68 |
| holdout | normal | 1 | inc_multistart_local | 1637.40 | 523.32 | 108.10 |
| holdout | normal | 3 | inc_multistart_local | 1683.20 | 1083.94 | 966.89 |
| holdout | normal | 5 | inc_multistart_local | 1760.80 | 948.95 | 937.18 |
| holdout | urgent | 1 | legacy_all | 1649.60 | 746.08 | 472.09 |
| holdout | urgent | 3 | legacy_all | 1693.60 | 2123.57 | 2144.72 |
| holdout | urgent | 5 | legacy_all | 1812.40 | 2249.84 | 2269.94 |
| holdout | normal | 1 | legacy_all | 1653.20 | 525.92 | 414.86 |
| holdout | normal | 3 | legacy_all | 1688.00 | 1165.72 | 2036.47 |
| holdout | normal | 5 | legacy_all | 1811.00 | 1172.29 | 2007.34 |
| holdout | urgent | 1 | portfolio_local | 1649.00 | 738.48 | 167.39 |
| holdout | urgent | 3 | portfolio_local | 1685.20 | 1883.46 | 838.82 |
| holdout | urgent | 5 | portfolio_local | 1775.60 | 1899.12 | 1454.22 |
| holdout | normal | 1 | portfolio_local | 1634.80 | 512.70 | 186.46 |
| holdout | normal | 3 | portfolio_local | 1675.80 | 1019.67 | 862.07 |
| holdout | normal | 5 | portfolio_local | 1750.00 | 947.06 | 1462.10 |
| holdout | urgent | 1 | screen_local | 1649.00 | 738.48 | 66.41 |
| holdout | urgent | 3 | screen_local | 1689.00 | 1925.24 | 256.06 |
| holdout | urgent | 5 | screen_local | 1772.00 | 2015.79 | 499.31 |
| holdout | normal | 1 | screen_local | 1634.80 | 512.70 | 79.31 |
| holdout | normal | 3 | screen_local | 1677.80 | 1034.48 | 300.66 |
| holdout | normal | 5 | screen_local | 1768.60 | 947.76 | 510.06 |

## Methods

- `legacy_all`: historical full-graph Greedy, all future slots.
- `fast_all`: identical decisions using a streamlined complete DAG evaluator.
- `inc_all`: identical decision rule using exact downstream delay propagation.
- `screen12`: proxy-ranked 12 positions plus best position on each eligible machine; not exhaustive.
- `_look`: minimum remaining-work suffix estimate for partial new jobs.
- `multistart`: distinct due-priority, reversed, and shuffled job orders.
- `beam3`: retains three distinct full machine queues, fixing historical gap-collision deduplication.
- `portfolio`: choose the best weighted objective across screened Greedy, multistart and Beam.
- `_local`: up to two shuffled sweeps relocating only new operations.
- `_escape`: six seeded new-job destroy/repair iterations with decaying-temperature uphill acceptance; best solution retained.
- `inc_dual_local`: exhaustive incremental Greedy with and without lookahead, followed by local relocation.
- `inc_multistart_local`: exhaustive incremental multi-start plus local relocation.
- `frontier2`: two-state beam choosing the next operation across all incomplete new jobs, rather than a fixed whole-job order.

## Caveats

- Historical Beam results had an incomplete deduplication key. Corrected runs are separate, not silently substituted.
- This does not yet integrate insertion into the dynamic high-level environment or change trained PPO models.
- Full-rescheduling PPO results are not fixed-backbone competitors; lower TD alone is not an equal-constraint comparison.
- Mean performance does not imply dominance on every case, and runtime varies with machine load.
