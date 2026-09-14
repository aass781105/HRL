# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `60`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `[5.0, 1.0, 0.0, -0.5, -1.0, -1.5]`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`; new-job due dates are `due = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `insertion` (Insertion): Official fixed-backbone insertion method: multi-start incremental search followed by restricted local relocation.
- `ppo_append` (PPO append after fixed old schedule): Reference PPO schedules only new jobs after the fixed tail of every old machine queue.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1317.61/145.09 | 1659.85/81.76 | 3396.94/1781.01 | 4631.16/2220.75 | 789.59/730.36 | 5420.75/2579.56 | 278.07/85.50 | 41.95/7.93 |
| insertion | 1.000 | 1584.29/1114.62 | 1701.67/88.53 | 3396.94/1781.01 | 4717.31/2091.03 | 1379.89/1110.91 | 6097.20/2665.44 | 0.00/0.00 | 0.00/0.00 |
| ppo_append | 1.000 | 85.32/53.28 | 1780.40/107.23 | 3396.94/1781.01 | 3396.94/1781.01 | 4415.54/2596.04 | 7812.48/3028.03 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| insertion | 58 | 56 |
| ppo_append | 2 | 4 |

## Total TD by New-Job Count

| New jobs | Insertion | PPO append after fixed old schedule | Reference PPO |
|---:|---:|---:|---:|
| 1 | 4322.31 +/- 1876.64 | 4828.69 +/- 1703.59 | 4144.20 +/- 2008.18 |
| 3 | 6258.74 +/- 2141.61 | 8001.19 +/- 1771.64 | 5443.59 +/- 2239.76 |
| 5 | 7710.54 +/- 2725.10 | 10607.55 +/- 2171.41 | 6674.47 +/- 2776.89 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 30 | 1355.96 | 1653.77 | 3396.94 | 4319.69 | 4672.53 | 249.83 | 41.60 |
| normal | Insertion | 30 | 1480.59 | 1698.57 | 3396.94 | 4416.63 | 5267.70 | 0.00 | 0.00 |
| normal | PPO append after fixed old schedule | 30 | 88.94 | 1777.87 | 3396.94 | 3396.94 | 7032.05 | 0.00 | 0.00 |
| urgent | Reference PPO | 30 | 1279.26 | 1665.93 | 3396.94 | 4942.63 | 6168.98 | 306.30 | 42.30 |
| urgent | Insertion | 30 | 1687.98 | 1704.77 | 3396.94 | 5017.99 | 6926.69 | 0.00 | 0.00 |
| urgent | PPO append after fixed old schedule | 30 | 81.69 | 1782.93 | 3396.94 | 3396.94 | 8592.91 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`1361.97`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed05_init50_new1_normal_kp1p0614877653256503` (`1479.00`).
- Among fixed-Backbone methods, `insertion` has the lowest mean total TD (`6097.20`), while `insertion` has the lowest mean MK (`1701.67`).
- `ppo_append` is the fastest fixed-Backbone method at `85.32` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `278.07` and old machine changes `41.95`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_ppo_append_60/20260908_132000`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
