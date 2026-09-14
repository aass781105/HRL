# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `90`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[40]`; inserted jobs: `[5, 10, 20]`; due sampling: `alpha Uniform(-0.1, 1.5)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha`; new-job due dates are `due = alpha * initial_MK`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.
- Gantt charts are generated only for seed 1; new-job operations are drawn with black borders.
- Start abs diff sum is computed over old operations as sum(abs(after_start - original_start)); new operations are excluded.

## Compared Methods

- `greedy_insertion` (Greedy insertion): Official fixed-backbone greedy insertion method: one incremental construction ordered by ascending due date only, without post-construction relocation.
- `tabu_insertion` (Tabu Search insertion): Fixed-backbone Tabu Search initialized by greedy insertion. Each move relocates one new OP to a legal machine queue position; candidate positions use seeded uniform sampling, tabu reverse moves are temporarily blocked, and aspiration allows new global-best solutions. Fitness is fixed at 0.5 MK + 0.5 TD.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Start abs diff sum mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1259.39/196.72 | 1650.34/199.73 | 3427.51/1901.46 | 6566.36/4042.26 | 2985.68/3534.07 | 9552.04/7116.43 | 34215.38/17060.62 | 264.88/109.59 | 37.37/6.97 |
| greedy_insertion | 1.000 | 1480.08/1110.59 | 1771.38/245.31 | 3427.51/1901.46 | 6782.95/4097.61 | 5725.22/5784.24 | 12508.18/9240.69 | 22359.80/19361.47 | 0.00/0.00 | 0.00/0.00 |
| tabu_insertion | 1.000 | 14575.24/5390.49 | 1735.84/238.68 | 3427.51/1901.46 | 6274.02/3787.65 | 5238.46/5420.47 | 11512.48/8653.33 | 20107.12/17490.57 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy_insertion | 9 | 24 |
| tabu_insertion | 81 | 66 |

## Total TD by New-Job Count

| New jobs | Greedy insertion | Tabu Search insertion | Reference PPO |
|---:|---:|---:|---:|
| 5 | 6285.26 +/- 3360.00 | 5908.48 +/- 3231.39 | 5118.78 +/- 3017.31 |
| 10 | 10362.75 +/- 5361.53 | 9547.07 +/- 5056.32 | 7792.84 +/- 4147.38 |
| 20 | 20876.52 +/- 10137.99 | 19081.89 +/- 9801.46 | 15744.50 +/- 8033.11 |

## Comparison by New-Job Count

Start abs diff sum is the sum of `abs(after_start - original_start)` over old-job operations. New operations are excluded because they have no original start time.

| New jobs | Method | Cases | Feasible | MK mean/std | TD mean/std | Runtime ms mean/std | Start abs diff sum mean/std | Flip mean/std | Machine change mean/std |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Reference PPO | 30 | 1.000 | 1457.53/74.46 | 5118.78/3017.31 | 1041.82/46.52 | 22245.53/7312.61 | 218.30/79.98 | 36.57/7.79 |
| 5 | Greedy insertion | 30 | 1.000 | 1533.63/76.33 | 6285.26/3360.00 | 416.28/78.11 | 13143.20/9544.17 | 0.00/0.00 | 0.00/0.00 |
| 5 | Tabu Search insertion | 30 | 1.000 | 1505.43/84.47 | 5908.48/3231.39 | 9227.68/184.43 | 10997.70/7777.90 | 0.00/0.00 | 0.00/0.00 |
| 10 | Reference PPO | 30 | 1.000 | 1602.43/82.40 | 7792.84/4147.38 | 1234.01/58.62 | 32476.73/10963.46 | 252.60/76.15 | 37.27/6.98 |
| 10 | Greedy insertion | 30 | 1.000 | 1713.33/109.98 | 10362.75/5361.53 | 1047.41/120.78 | 20626.40/14604.25 | 0.00/0.00 | 0.00/0.00 |
| 10 | Tabu Search insertion | 30 | 1.000 | 1677.63/106.90 | 9547.07/5056.32 | 12620.11/496.29 | 18812.17/12609.69 | 0.00/0.00 | 0.00/0.00 |
| 20 | Reference PPO | 30 | 1.000 | 1891.07/99.61 | 15744.50/8033.11 | 1502.34/59.01 | 47923.87/19112.82 | 323.73/134.35 | 38.27/5.90 |
| 20 | Greedy insertion | 30 | 1.000 | 2067.17/123.40 | 20876.52/10137.99 | 2976.56/348.14 | 33309.80/24746.15 | 0.00/0.00 | 0.00/0.00 |
| 20 | Tabu Search insertion | 30 | 1.000 | 2024.47/112.07 | 19081.89/9801.46 | 21877.92/1069.40 | 30511.50/22480.01 | 0.00/0.00 | 0.00/0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Reference PPO | 90 | 1259.39 | 1650.34 | 3427.51 | 6566.36 | 9552.04 | 264.88 | 37.37 |
| mk_work | Greedy insertion | 90 | 1480.08 | 1771.38 | 3427.51 | 6782.95 | 12508.18 | 0.00 | 0.00 |
| mk_work | Tabu Search insertion | 90 | 14575.24 | 1735.84 | 3427.51 | 6274.02 | 11512.48 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1491.29`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed17_init40_new5_mk_work_a1p3823_kp0` (`1329.00`).
- Among fixed-Backbone methods, `tabu_insertion` has the lowest mean total TD (`11512.48`), while `tabu_insertion` has the lowest mean MK (`1735.84`).
- `greedy_insertion` is the fastest fixed-Backbone method at `1480.08` ms mean. `full_ppo_reference` has mean old flips `264.88` and old machine changes `37.37`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/ppo_greedy_tabu_30seed/20260911_202159`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `new_job_summary.csv`: long-form means/std by new-job count for MK, TD, runtime, start-time shift, PPO flips, and machine changes.
- `new_job_comparison.csv`: one wide comparison row for each new-job count.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: seed 1 only, one multi-panel Gantt chart per new-job count; new-job operations have black borders.
