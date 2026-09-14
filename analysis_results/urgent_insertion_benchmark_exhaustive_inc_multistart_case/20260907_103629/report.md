# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `[5.0, 1.0, 0.0, -0.5, -1.0, -1.5]`.
- Cut rule: `t_cut = 0.5 * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `inc_multistart_local` (Optimized multistart + local): Compared method.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inc_multistart_local | 1.000 | 3963.61/0.00 | 1803.00/0.00 | 182.55/0.00 | 1643.39/0.00 | 366.81/0.00 | 2010.20/0.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 1 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_multistart_local | 1 | 1 |

## Total TD by New-Job Count

| New jobs | Optimized multistart + local |
|---:|---:|
| 5 | 2010.20 +/- 0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Optimized multistart + local | 1 | 3963.61 | 1803.00 | 182.55 | 1643.39 | 2010.20 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `inc_multistart_local` on `seed03_init50_new5_normal_kp2p8545909273354217` (`2010.20`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `inc_multistart_local` on `seed03_init50_new5_normal_kp2p8545909273354217` (`1803.00`).
- Among fixed-Backbone methods, `inc_multistart_local` has the lowest mean total TD (`2010.20`), while `inc_multistart_local` has the lowest mean MK (`1803.00`).
- `inc_multistart_local` is the fastest fixed-Backbone method at `3963.61` ms mean. `full_ppo` was not included in this run.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `8` / `0.25` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_exhaustive_inc_multistart_case/20260907_103629`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
