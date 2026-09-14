# Insertion Optimization Results

Runtime is solver-only wall time in milliseconds; audit and PPO initial scheduling are excluded.
All methods optimize 0.5 MK + 0.5 TD. Old assignments/order stay fixed.

| Group | Method | N | MK | TD | Time ms |
|---|---|---:|---:|---:|---:|
| all | frontier2 | 60 | 1697.23 | 1216.18 | 1284.67 |
| all | inc_all | 60 | 1701.22 | 1308.38 | 193.36 |
| all | inc_dual_local | 60 | 1685.30 | 1160.86 | 610.51 |
| all | inc_multistart_local | 60 | 1682.47 | 1105.45 | 1006.96 |
| urgent | frontier2 | 30 | 1698.47 | 1694.45 | 1363.83 |
| urgent | inc_all | 30 | 1692.97 | 1768.41 | 206.63 |
| urgent | inc_dual_local | 30 | 1686.57 | 1647.00 | 629.22 |
| urgent | inc_multistart_local | 30 | 1686.57 | 1560.05 | 1048.37 |
| normal | frontier2 | 30 | 1696.00 | 737.91 | 1205.52 |
| normal | inc_all | 30 | 1709.47 | 848.35 | 180.08 |
| normal | inc_dual_local | 30 | 1684.03 | 674.73 | 591.80 |
| normal | inc_multistart_local | 30 | 1678.37 | 650.84 | 965.55 |
| new1 | frontier2 | 20 | 1620.45 | 431.45 | 105.91 |
| new1 | inc_all | 20 | 1627.45 | 456.79 | 46.91 |
| new1 | inc_dual_local | 20 | 1618.20 | 431.15 | 143.47 |
| new1 | inc_multistart_local | 20 | 1618.20 | 431.15 | 141.69 |
| new3 | frontier2 | 20 | 1707.95 | 1345.59 | 1150.20 |
| new3 | inc_all | 20 | 1719.35 | 1489.42 | 217.31 |
| new3 | inc_dual_local | 20 | 1696.70 | 1308.72 | 652.78 |
| new3 | inc_multistart_local | 20 | 1692.60 | 1238.05 | 1055.01 |
| new5 | frontier2 | 20 | 1763.30 | 1871.51 | 2597.90 |
| new5 | inc_all | 20 | 1756.85 | 1978.93 | 315.85 |
| new5 | inc_dual_local | 20 | 1741.00 | 1742.72 | 1035.28 |
| new5 | inc_multistart_local | 20 | 1736.60 | 1647.14 | 1824.19 |

## TD / Runtime Pareto Frontier

inc_all, inc_dual_local, inc_multistart_local

These are aggregate tradeoffs, not proof of superiority on every case.
