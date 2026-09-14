# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `30`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[40]`; inserted jobs: `[5, 10, 20]`; due sampling: `alpha Uniform(-0.1, 1.5)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha`; new-job due dates are `due = alpha * initial_MK`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.
- Gantt charts are generated only for seed 1; new-job operations are drawn with black borders.
- Start abs diff sum is computed over old operations as sum(abs(after_start - original_start)); new operations are excluded.

## Compared Methods

- `tabu_insertion_random_shortlist` (Tabu Search with random shortlist): Analysis-only fixed-backbone Tabu Search with the same initialization, neighborhood, Tabu rules, and fitness as Tabu Search, but samples a seeded uniform shortlist of legal positions instead of ranking by the finish/delay proxy.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Start abs diff sum mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tabu_insertion_random_shortlist | 1.000 | 13304.75/5448.68 | 1716.03/222.43 | 3280.61/2093.56 | 6197.61/4446.36 | 5381.39/5862.39 | 11579.00/9757.55 | 21291.97/18207.39 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 1 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| tabu_insertion_random_shortlist | 30 | 30 |

## Total TD by New-Job Count

| New jobs | Tabu Search with random shortlist |
|---:|---:|
| 5 | 6054.32 +/- 3581.16 |
| 10 | 9155.11 +/- 4646.46 |
| 20 | 19527.58 +/- 12314.13 |

## Comparison by New-Job Count

Start abs diff sum is the sum of `abs(after_start - original_start)` over old-job operations. New operations are excluded because they have no original start time.

| New jobs | Method | Cases | Feasible | MK mean/std | TD mean/std | Runtime ms mean/std | Start abs diff sum mean/std | Flip mean/std | Machine change mean/std |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Tabu Search with random shortlist | 10 | 1.000 | 1494.90/78.22 | 6054.32/3581.16 | 7851.20/246.54 | 12078.00/8411.08 | 0.00/0.00 | 0.00/0.00 |
| 10 | Tabu Search with random shortlist | 10 | 1.000 | 1656.50/69.99 | 9155.11/4646.46 | 11375.98/349.21 | 19437.30/12548.74 | 0.00/0.00 | 0.00/0.00 |
| 20 | Tabu Search with random shortlist | 10 | 1.000 | 1996.70/78.69 | 19527.58/12314.13 | 20687.08/959.92 | 32360.60/23568.15 | 0.00/0.00 | 0.00/0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Tabu Search with random shortlist | 30 | 13304.75 | 1716.03 | 3280.61 | 6197.61 | 11579.00 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `tabu_insertion_random_shortlist` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1675.59`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `tabu_insertion_random_shortlist` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1334.00`).
- Among fixed-Backbone methods, `tabu_insertion_random_shortlist` has the lowest mean total TD (`11579.00`), while `tabu_insertion_random_shortlist` has the lowest mean MK (`1716.03`).
- `tabu_insertion_random_shortlist` is the fastest fixed-Backbone method at `13304.75` ms mean. Reference PPO was not included in this run.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/tabu_random_shortlist_10seed/20260912_180637`.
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
