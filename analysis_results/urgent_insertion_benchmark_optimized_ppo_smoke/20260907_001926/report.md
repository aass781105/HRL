# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `inc_all` (Optimized incremental Greedy): Compared method.
- `inc_dual_local` (Optimized dual-search + local): Compared method.
- `inc_multistart_local` (Optimized multistart + local): Compared method.
- `frontier2` (Optimized Frontier-2): Compared method.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Old TD mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frontier2 | 1.000 | 47.81/0.00 | 1650.00/0.00 | 27.59/0.00 | 448.86/0.00 | 476.45/0.00 | 0.00/0.00 | 0.00/0.00 |
| full_ppo_reference | 1.000 | 275.00/0.00 | 1598.00/0.00 | 0.00/0.00 | 592.86/0.00 | 592.86/0.00 | 32.00/0.00 | 20.00/0.00 |
| full_ppo_stability | 1.000 | 297.74/0.00 | 1604.00/0.00 | 8.44/0.00 | 571.86/0.00 | 580.31/0.00 | 53.00/0.00 | 12.00/0.00 |
| inc_all | 1.000 | 236.35/0.00 | 1650.00/0.00 | 27.59/0.00 | 448.86/0.00 | 476.45/0.00 | 0.00/0.00 | 0.00/0.00 |
| inc_dual_local | 1.000 | 67.70/0.00 | 1650.00/0.00 | 27.59/0.00 | 448.86/0.00 | 476.45/0.00 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_local | 1.000 | 68.19/0.00 | 1650.00/0.00 | 27.59/0.00 | 448.86/0.00 | 476.45/0.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_all | 1 | 1 |
| inc_dual_local | 0 | 0 |
| inc_multistart_local | 0 | 0 |
| frontier2 | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Optimized incremental Greedy | Optimized dual-search + local | Optimized multistart + local | Optimized Frontier-2 | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 580.31 +/- 0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|
| urgent | Optimized Frontier-2 | 1 | 47.81 | 1650.00 | 476.45 | 0.00 | 0.00 |
| urgent | Reference PPO | 1 | 275.00 | 1598.00 | 592.86 | 32.00 | 20.00 |
| urgent | Stability PPO | 1 | 297.74 | 1604.00 | 580.31 | 53.00 | 12.00 |
| urgent | Optimized incremental Greedy | 1 | 236.35 | 1650.00 | 476.45 | 0.00 | 0.00 |
| urgent | Optimized dual-search + local | 1 | 67.70 | 1650.00 | 476.45 | 0.00 | 0.00 |
| urgent | Optimized multistart + local | 1 | 68.19 | 1650.00 | 476.45 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `inc_all` on `seed01_init50_new1_urgent_km0p8363249198706899` (`476.45`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new1_urgent_km0p8363249198706899` (`1598.00`).
- Among fixed-Backbone methods, `inc_all` has the lowest mean total TD (`476.45`), while `inc_all` has the lowest mean MK (`1650.00`).
- `frontier2` is the fastest fixed-Backbone method at `47.81` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `32.00` and old machine changes `20.00`.
- `full_ppo_stability` has mean MK `1604.00`, total TD `580.31`, old flips `53.00`, and old machine changes `12.00`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `0` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `8` / `0.25` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_optimized_ppo_smoke/20260907_001926`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
