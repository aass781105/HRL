# Insertion Optimization Results

Runtime is solver-only wall time in milliseconds; audit and PPO initial scheduling are excluded.
All methods optimize 0.5 MK + 0.5 TD. Old assignments/order stay fixed.

| Group | Method | N | MK | TD | Time ms |
|---|---|---:|---:|---:|---:|
| all | beam_local | 60 | 1683.58 | 1180.24 | 490.95 |
| all | portfolio | 60 | 1688.95 | 1211.08 | 672.81 |
| all | portfolio_escape | 60 | 1683.48 | 1149.12 | 947.62 |
| all | portfolio_local | 60 | 1679.37 | 1124.25 | 867.44 |
| all | screen_local | 60 | 1682.52 | 1189.04 | 287.34 |
| urgent | beam_local | 30 | 1691.33 | 1660.14 | 487.29 |
| urgent | portfolio | 30 | 1694.83 | 1674.51 | 673.43 |
| urgent | portfolio_escape | 30 | 1689.17 | 1589.61 | 959.02 |
| urgent | portfolio_local | 30 | 1687.77 | 1576.27 | 859.82 |
| urgent | screen_local | 30 | 1687.27 | 1647.77 | 289.77 |
| normal | beam_local | 30 | 1675.83 | 700.34 | 494.61 |
| normal | portfolio | 30 | 1683.07 | 747.66 | 672.19 |
| normal | portfolio_escape | 30 | 1677.80 | 708.63 | 936.22 |
| normal | portfolio_local | 30 | 1670.97 | 672.22 | 875.06 |
| normal | screen_local | 30 | 1677.77 | 730.32 | 284.92 |
| new1 | beam_local | 20 | 1619.55 | 426.12 | 119.75 |
| new1 | portfolio | 20 | 1622.25 | 426.84 | 150.99 |
| new1 | portfolio_escape | 20 | 1622.25 | 426.84 | 340.99 |
| new1 | portfolio_local | 20 | 1619.55 | 426.12 | 183.05 |
| new1 | screen_local | 20 | 1617.20 | 432.38 | 72.12 |
| new3 | beam_local | 20 | 1699.35 | 1303.38 | 478.43 |
| new3 | portfolio | 20 | 1698.40 | 1330.31 | 663.88 |
| new3 | portfolio_escape | 20 | 1692.15 | 1258.82 | 963.09 |
| new3 | portfolio_local | 20 | 1688.10 | 1223.10 | 828.13 |
| new3 | screen_local | 20 | 1695.60 | 1302.55 | 269.22 |
| new5 | beam_local | 20 | 1731.85 | 1811.22 | 874.66 |
| new5 | portfolio | 20 | 1746.20 | 1876.11 | 1203.55 |
| new5 | portfolio_escape | 20 | 1736.05 | 1761.69 | 1538.77 |
| new5 | portfolio_local | 20 | 1730.45 | 1723.53 | 1591.15 |
| new5 | screen_local | 20 | 1734.75 | 1832.20 | 520.69 |

## TD / Runtime Pareto Frontier

beam_local, portfolio_local, screen_local

These are aggregate tradeoffs, not proof of superiority on every case.
