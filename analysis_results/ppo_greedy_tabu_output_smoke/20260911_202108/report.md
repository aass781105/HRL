# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[40]`; inserted jobs: `[5]`; due sampling: `alpha Uniform(-0.1, 1.5)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha`; new-job due dates are `due = alpha * initial_MK`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.
- Gantt charts are generated only for seed 1; new-job operations are drawn with black borders.
- Start abs diff sum is computed over old operations as sum(abs(after_start - original_start)); new operations are excluded.

## Compared Methods

- `greedy_insertion` (Greedy insertion): Official fixed-backbone greedy insertion method: multi-start incremental search followed by restricted local relocation.
- `tabu_insertion` (Tabu Search insertion): Fixed-backbone Tabu Search initialized by greedy insertion. Each move relocates one new OP to a legal machine queue position; tabu reverse moves are temporarily blocked, with aspiration for new global-best solutions. Fitness is fixed at 0.5 MK + 0.5 TD.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Start abs diff sum mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1002.49/0.00 | 1369.00/0.00 | 1675.59/0.00 | 1491.29/0.00 | 0.00/0.00 | 1491.29/0.00 | 17782.00/0.00 | 194.00/0.00 | 50.00/0.00 |
| greedy_insertion | 1.000 | 2163.99/0.00 | 1335.00/0.00 | 1675.59/0.00 | 1675.59/0.00 | 0.00/0.00 | 1675.59/0.00 | 2329.00/0.00 | 0.00/0.00 | 0.00/0.00 |
| tabu_insertion | 1.000 | 1923.25/0.00 | 1335.00/0.00 | 1675.59/0.00 | 1675.59/0.00 | 0.00/0.00 | 1675.59/0.00 | 2329.00/0.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy_insertion | 1 | 1 |
| tabu_insertion | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Greedy insertion | Tabu Search insertion | Reference PPO |
|---:|---:|---:|---:|
| 5 | 1675.59 +/- 0.00 | 1675.59 +/- 0.00 | 1491.29 +/- 0.00 |

## Comparison by New-Job Count

Start abs diff sum is the sum of `abs(after_start - original_start)` over old-job operations. New operations are excluded because they have no original start time.

| New jobs | Method | Cases | Feasible | MK mean/std | TD mean/std | Runtime ms mean/std | Start abs diff sum mean/std | Flip mean/std | Machine change mean/std |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Reference PPO | 1 | 1.000 | 1369.00/0.00 | 1491.29/0.00 | 1002.49/0.00 | 17782.00/0.00 | 194.00/0.00 | 50.00/0.00 |
| 5 | Greedy insertion | 1 | 1.000 | 1335.00/0.00 | 1675.59/0.00 | 2163.99/0.00 | 2329.00/0.00 | 0.00/0.00 | 0.00/0.00 |
| 5 | Tabu Search insertion | 1 | 1.000 | 1335.00/0.00 | 1675.59/0.00 | 1923.25/0.00 | 2329.00/0.00 | 0.00/0.00 | 0.00/0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Reference PPO | 1 | 1002.49 | 1369.00 | 1675.59 | 1491.29 | 1491.29 | 194.00 | 50.00 |
| mk_work | Greedy insertion | 1 | 2163.99 | 1335.00 | 1675.59 | 1675.59 | 1675.59 | 0.00 | 0.00 |
| mk_work | Tabu Search insertion | 1 | 1923.25 | 1335.00 | 1675.59 | 1675.59 | 1675.59 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1491.29`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `greedy_insertion` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1335.00`).
- Among fixed-Backbone methods, `greedy_insertion` has the lowest mean total TD (`1675.59`), while `greedy_insertion` has the lowest mean MK (`1335.00`).
- `tabu_insertion` is the fastest fixed-Backbone method at `1923.25` ms mean. `full_ppo_reference` has mean old flips `194.00` and old machine changes `50.00`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/ppo_greedy_tabu_output_smoke/20260911_202108`.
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
- `gantt/`: one multi-panel Gantt chart per case.
