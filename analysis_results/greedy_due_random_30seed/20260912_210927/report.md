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

- `greedy_insertion_due_only` (Greedy insertion with due-date order only): Analysis-only greedy insertion: one incremental construction using ascending new-job due dates only; job id breaks equal due dates.
- `greedy_insertion_random_only` (Greedy insertion with random order only): Analysis-only greedy insertion: one incremental construction using one seeded random new-job order.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Start abs diff sum mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy_insertion_due_only | 1.000 | 1480.08/1110.59 | 1771.38/245.31 | 3427.51/1901.46 | 6782.95/4097.61 | 5725.22/5784.24 | 12508.18/9240.69 | 22359.80/19361.47 | 0.00/0.00 | 0.00/0.00 |
| greedy_insertion_random_only | 1.000 | 1475.00/1115.08 | 1780.01/235.96 | 3427.51/1901.46 | 6680.75/3992.03 | 5848.07/5973.97 | 12528.82/9340.00 | 21687.78/18783.40 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy_insertion_due_only | 50 | 56 |
| greedy_insertion_random_only | 40 | 34 |

## Total TD by New-Job Count

| New jobs | Greedy insertion with due-date order only | Greedy insertion with random order only |
|---:|---:|---:|
| 5 | 6285.26 +/- 3360.00 | 6218.52 +/- 3365.80 |
| 10 | 10362.75 +/- 5361.53 | 10429.78 +/- 5389.06 |
| 20 | 20876.52 +/- 10137.99 | 20938.14 +/- 10314.74 |

## Comparison by New-Job Count

Start abs diff sum is the sum of `abs(after_start - original_start)` over old-job operations. New operations are excluded because they have no original start time.

| New jobs | Method | Cases | Feasible | MK mean/std | TD mean/std | Runtime ms mean/std | Start abs diff sum mean/std | Flip mean/std | Machine change mean/std |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Greedy insertion with due-date order only | 30 | 1.000 | 1533.63/76.33 | 6285.26/3360.00 | 416.28/78.11 | 13143.20/9544.17 | 0.00/0.00 | 0.00/0.00 |
| 5 | Greedy insertion with random order only | 30 | 1.000 | 1545.07/77.01 | 6218.52/3365.80 | 405.09/34.79 | 12461.33/8961.24 | 0.00/0.00 | 0.00/0.00 |
| 10 | Greedy insertion with due-date order only | 30 | 1.000 | 1713.33/109.98 | 10362.75/5361.53 | 1047.41/120.78 | 20626.40/14604.25 | 0.00/0.00 | 0.00/0.00 |
| 10 | Greedy insertion with random order only | 30 | 1.000 | 1732.50/108.86 | 10429.78/5389.06 | 1043.81/126.37 | 19843.40/13444.33 | 0.00/0.00 | 0.00/0.00 |
| 20 | Greedy insertion with due-date order only | 30 | 1.000 | 2067.17/123.40 | 20876.52/10137.99 | 2976.56/348.14 | 33309.80/24746.15 | 0.00/0.00 | 0.00/0.00 |
| 20 | Greedy insertion with random order only | 30 | 1.000 | 2062.47/109.62 | 20938.14/10314.74 | 2976.09/359.37 | 32758.60/24213.69 | 0.00/0.00 | 0.00/0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Greedy insertion with due-date order only | 90 | 1480.08 | 1771.38 | 3427.51 | 6782.95 | 12508.18 | 0.00 | 0.00 |
| mk_work | Greedy insertion with random order only | 90 | 1475.00 | 1780.01 | 3427.51 | 6680.75 | 12528.82 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `greedy_insertion_due_only` on `seed23_init40_new5_mk_work_a1p1809_kp0` (`1623.93`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `greedy_insertion_random_only` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1379.00`).
- Among fixed-Backbone methods, `greedy_insertion_due_only` has the lowest mean total TD (`12508.18`), while `greedy_insertion_due_only` has the lowest mean MK (`1771.38`).
- `greedy_insertion_random_only` is the fastest fixed-Backbone method at `1475.00` ms mean. Reference PPO was not included in this run.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/greedy_due_random_30seed/20260912_210927`.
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
