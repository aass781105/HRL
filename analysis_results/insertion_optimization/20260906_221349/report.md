# Insertion Optimization Results

Runtime is solver-only wall time in milliseconds; audit and PPO initial scheduling are excluded.
All methods optimize 0.5 MK + 0.5 TD. Old assignments/order stay fixed.

| Group | Method | N | MK | TD | Time ms |
|---|---|---:|---:|---:|---:|
| all | inc_all | 30 | 1717.97 | 1330.57 | 111.23 |
| all | inc_multistart_local | 30 | 1696.50 | 1175.73 | 690.21 |
| all | legacy_all | 30 | 1717.97 | 1330.57 | 1557.57 |
| all | portfolio_local | 30 | 1695.07 | 1166.75 | 828.51 |
| all | screen_local | 30 | 1698.53 | 1195.74 | 285.30 |
| urgent | inc_all | 15 | 1718.53 | 1706.50 | 118.90 |
| urgent | inc_multistart_local | 15 | 1699.20 | 1499.39 | 709.70 |
| urgent | legacy_all | 15 | 1718.53 | 1706.50 | 1628.92 |
| urgent | portfolio_local | 15 | 1703.27 | 1507.02 | 820.14 |
| urgent | screen_local | 15 | 1703.33 | 1559.84 | 273.93 |
| normal | inc_all | 15 | 1717.40 | 954.64 | 103.55 |
| normal | inc_multistart_local | 15 | 1693.80 | 852.07 | 670.72 |
| normal | legacy_all | 15 | 1717.40 | 954.64 | 1486.22 |
| normal | portfolio_local | 15 | 1686.87 | 826.48 | 836.88 |
| normal | screen_local | 15 | 1693.73 | 831.65 | 296.68 |
| new1 | inc_all | 10 | 1651.40 | 636.00 | 30.01 |
| new1 | inc_multistart_local | 10 | 1643.20 | 630.90 | 109.18 |
| new1 | legacy_all | 10 | 1651.40 | 636.00 | 443.47 |
| new1 | portfolio_local | 10 | 1641.90 | 625.59 | 176.92 |
| new1 | screen_local | 10 | 1641.90 | 625.59 | 72.86 |
| new3 | inc_all | 10 | 1690.80 | 1644.64 | 177.80 |
| new3 | inc_multistart_local | 10 | 1681.60 | 1468.91 | 1000.53 |
| new3 | legacy_all | 10 | 1690.80 | 1644.64 | 2090.60 |
| new3 | portfolio_local | 10 | 1680.50 | 1451.57 | 850.45 |
| new3 | screen_local | 10 | 1683.40 | 1479.86 | 278.36 |
| new5 | inc_all | 10 | 1811.70 | 1711.06 | 125.87 |
| new5 | inc_multistart_local | 10 | 1764.70 | 1427.38 | 960.93 |
| new5 | legacy_all | 10 | 1811.70 | 1711.06 | 2138.64 |
| new5 | portfolio_local | 10 | 1762.80 | 1423.09 | 1458.16 |
| new5 | screen_local | 10 | 1770.30 | 1481.78 | 504.69 |

## TD / Runtime Pareto Frontier

inc_all, inc_multistart_local, portfolio_local, screen_local

These are aggregate tradeoffs, not proof of superiority on every case.

## Paired TD Differences vs Legacy All Slots

| Method | Pairs | Better / Equal / Worse | Mean TD delta |
|---|---:|---|---:|
| inc_all | 30 | [0, 30, 0] | 0.00 |
| inc_multistart_local | 30 | [21, 9, 0] | -154.84 |
| legacy_all | 30 | [0, 30, 0] | 0.00 |
| portfolio_local | 30 | [22, 8, 0] | -163.82 |
| screen_local | 30 | [21, 9, 0] | -134.83 |
