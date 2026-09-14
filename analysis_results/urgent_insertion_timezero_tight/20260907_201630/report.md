# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `60`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`; new-job due dates are `due = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `inc_multistart_local` (Optimized multistart + local): Multi-start incremental search followed by restricted local relocation.
- `inc_multistart_diverse_beam2_local` (Multistart diverse Beam-2 + local): Copy of inc_multistart_local using a construction Beam-2 whose second state has a distinct new-OP machine/queue-anchor structure.
- `inc_multistart_order_local` (Multistart order portfolio + local): Copy of inc_multistart_local with ten deterministic and four seeded-random job-order candidates.
- `inc_multistart_oldtd_local` (Multistart old-TD-aware + local): Copy of inc_multistart_local with at most six time-proxy positions plus six positions having the smallest exact old-job TD increase.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1236.16/137.73 | 1659.85/81.76 | 3396.94/1781.01 | 4631.16/2220.75 | 789.59/730.36 | 5420.75/2579.56 | 278.07/85.50 | 41.95/7.93 |
| inc_multistart_diverse_beam2_local | 1.000 | 3741.67/2723.82 | 1700.55/86.72 | 3396.94/1781.01 | 4718.15/2120.13 | 1383.54/1118.87 | 6101.69/2685.78 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_local | 1.000 | 1531.00/1073.16 | 1701.67/88.53 | 3396.94/1781.01 | 4717.31/2091.03 | 1379.89/1110.91 | 6097.20/2665.44 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_oldtd_local | 1.000 | 3050.09/2041.49 | 1700.92/88.87 | 3396.94/1781.01 | 4650.14/2039.37 | 1378.78/1107.60 | 6028.92/2606.09 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_order_local | 1.000 | 2418.24/2002.63 | 1701.02/87.13 | 3396.94/1781.01 | 4755.34/2085.59 | 1322.82/1095.11 | 6078.16/2630.45 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_multistart_local | 22 | 40 |
| inc_multistart_diverse_beam2_local | 6 | 5 |
| inc_multistart_order_local | 5 | 5 |
| inc_multistart_oldtd_local | 27 | 10 |

## Total TD by New-Job Count

| New jobs | Optimized multistart + local | Multistart diverse Beam-2 + local | Multistart order portfolio + local | Multistart old-TD-aware + local | Reference PPO |
|---:|---:|---:|---:|---:|---:|
| 1 | 4322.31 +/- 1876.64 | 4317.91 +/- 1888.20 | 4322.31 +/- 1876.64 | 4316.80 +/- 1869.78 | 4144.20 +/- 2008.18 |
| 3 | 6258.74 +/- 2141.61 | 6256.79 +/- 2155.55 | 6276.00 +/- 2113.17 | 6152.06 +/- 2046.53 | 5443.59 +/- 2239.76 |
| 5 | 7710.54 +/- 2725.10 | 7730.37 +/- 2751.36 | 7636.17 +/- 2687.19 | 7617.91 +/- 2686.88 | 6674.47 +/- 2776.89 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 30 | 1239.44 | 1653.77 | 3396.94 | 4319.69 | 4672.53 | 249.83 | 41.60 |
| normal | Multistart diverse Beam-2 + local | 30 | 3487.36 | 1697.60 | 3396.94 | 4411.98 | 5261.41 | 0.00 | 0.00 |
| normal | Optimized multistart + local | 30 | 1418.77 | 1698.57 | 3396.94 | 4416.63 | 5267.70 | 0.00 | 0.00 |
| normal | Multistart old-TD-aware + local | 30 | 2968.78 | 1698.03 | 3396.94 | 4376.68 | 5234.31 | 0.00 | 0.00 |
| normal | Multistart order portfolio + local | 30 | 2248.48 | 1696.77 | 3396.94 | 4522.51 | 5276.21 | 0.00 | 0.00 |
| urgent | Reference PPO | 30 | 1232.87 | 1665.93 | 3396.94 | 4942.63 | 6168.98 | 306.30 | 42.30 |
| urgent | Multistart diverse Beam-2 + local | 30 | 3995.98 | 1703.50 | 3396.94 | 5024.33 | 6941.97 | 0.00 | 0.00 |
| urgent | Optimized multistart + local | 30 | 1643.23 | 1704.77 | 3396.94 | 5017.99 | 6926.69 | 0.00 | 0.00 |
| urgent | Multistart old-TD-aware + local | 30 | 3131.41 | 1703.80 | 3396.94 | 4923.60 | 6823.54 | 0.00 | 0.00 |
| urgent | Multistart order portfolio + local | 30 | 2587.99 | 1705.27 | 3396.94 | 4988.18 | 6880.11 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`1361.97`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed05_init50_new1_normal_kp1p0614877653256503` (`1479.00`).
- Among fixed-Backbone methods, `inc_multistart_oldtd_local` has the lowest mean total TD (`6028.92`), while `inc_multistart_diverse_beam2_local` has the lowest mean MK (`1700.55`).
- `inc_multistart_local` is the fastest fixed-Backbone method at `1531.00` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `278.07` and old machine changes `41.95`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_timezero_tight/20260907_201630`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
