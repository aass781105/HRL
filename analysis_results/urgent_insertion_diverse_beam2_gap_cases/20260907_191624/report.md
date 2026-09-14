# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `16`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `inc_multistart_local` (Optimized multistart + local): Multi-start incremental search followed by restricted local relocation.
- `inc_multistart_diverse_beam2_local` (Multistart diverse Beam-2 + local): Copy of inc_multistart_local using a construction Beam-2 whose second state has a distinct new-OP machine/queue-anchor structure.
- `inc_multistart_order_local` (Multistart order portfolio + local): Copy of inc_multistart_local with ten deterministic and four seeded-random job-order candidates.
- `inc_multistart_oldtd_local` (Multistart old-TD-aware + local): Copy of inc_multistart_local with at most six time-proxy positions plus six positions having the smallest exact old-job TD increase.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 946.38/255.68 | 1703.81/91.07 | 72.84/75.86 | 159.27/182.62 | 610.07/694.12 | 769.34/812.12 | 184.56/62.33 | 29.38/6.87 |
| inc_multistart_diverse_beam2_local | 1.000 | 3320.14/1654.55 | 1755.94/79.45 | 72.84/75.86 | 818.32/500.11 | 725.73/688.14 | 1544.05/1069.97 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_local | 1.000 | 1314.30/584.08 | 1757.88/79.63 | 72.84/75.86 | 873.34/549.32 | 693.89/699.77 | 1567.24/1077.17 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_oldtd_local | 1.000 | 2770.69/1197.01 | 1757.44/79.83 | 72.84/75.86 | 868.51/545.45 | 700.33/715.80 | 1568.85/1088.24 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_order_local | 1.000 | 1953.18/1126.20 | 1753.69/80.83 | 72.84/75.86 | 847.27/557.10 | 700.33/712.66 | 1547.60/1117.78 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_multistart_local | 8 | 10 |
| inc_multistart_diverse_beam2_local | 2 | 1 |
| inc_multistart_order_local | 4 | 4 |
| inc_multistart_oldtd_local | 2 | 1 |

## Total TD by New-Job Count

| New jobs | Optimized multistart + local | Multistart diverse Beam-2 + local | Multistart order portfolio + local | Multistart old-TD-aware + local | Reference PPO |
|---:|---:|---:|---:|---:|---:|
| 3 | 1315.32 +/- 607.92 | 1295.22 +/- 621.95 | 1294.43 +/- 686.74 | 1314.20 +/- 608.07 | 690.27 +/- 562.31 |
| 5 | 1819.15 +/- 1350.60 | 1792.88 +/- 1333.79 | 1800.77 +/- 1378.07 | 1823.49 +/- 1367.14 | 848.41 +/- 995.18 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 8 | 989.97 | 1706.88 | 72.84 | 127.16 | 151.18 | 179.75 | 29.38 |
| normal | Multistart diverse Beam-2 + local | 8 | 3096.49 | 1760.00 | 72.84 | 689.18 | 898.18 | 0.00 | 0.00 |
| normal | Optimized multistart + local | 8 | 1267.47 | 1761.88 | 72.84 | 761.32 | 929.50 | 0.00 | 0.00 |
| normal | Multistart old-TD-aware + local | 8 | 2818.61 | 1761.38 | 72.84 | 758.07 | 925.50 | 0.00 | 0.00 |
| normal | Multistart order portfolio + local | 8 | 1892.91 | 1758.00 | 72.84 | 743.07 | 873.87 | 0.00 | 0.00 |
| urgent | Reference PPO | 8 | 902.79 | 1700.75 | 72.84 | 191.39 | 1387.50 | 189.38 | 29.38 |
| urgent | Multistart diverse Beam-2 + local | 8 | 3543.80 | 1751.88 | 72.84 | 947.46 | 2189.92 | 0.00 | 0.00 |
| urgent | Optimized multistart + local | 8 | 1361.13 | 1753.88 | 72.84 | 985.36 | 2204.97 | 0.00 | 0.00 |
| urgent | Multistart old-TD-aware + local | 8 | 2722.76 | 1753.50 | 72.84 | 978.95 | 2212.19 | 0.00 | 0.00 |
| urgent | Multistart order portfolio + local | 8 | 2013.45 | 1749.38 | 72.84 | 951.47 | 2221.33 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed01_init50_new3_normal_kp1p2100997496955648` (`9.73`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new3_normal_kp1p2100997496955648` (`1586.00`).
- Among fixed-Backbone methods, `inc_multistart_diverse_beam2_local` has the lowest mean total TD (`1544.05`), while `inc_multistart_order_local` has the lowest mean MK (`1753.69`).
- `inc_multistart_local` is the fastest fixed-Backbone method at `1314.30` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `184.56` and old machine changes `29.38`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full post-cut rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_diverse_beam2_gap_cases/20260907_191624`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
