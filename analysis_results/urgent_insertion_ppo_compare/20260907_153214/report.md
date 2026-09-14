# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `24`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `greedy` (Greedy): due/work-priority sequential insertion.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 749.26/296.00 | 1660.08/102.68 | 170.27/250.12 | 216.70/253.59 | 408.00/602.77 | 624.70/644.52 | 126.33/74.10 | 21.96/8.52 |
| full_ppo_stability | 1.000 | 779.71/320.07 | 1651.38/97.47 | 170.27/250.12 | 553.59/407.78 | 432.78/610.05 | 986.37/760.49 | 269.83/164.50 | 10.38/4.38 |
| greedy | 1.000 | 125.29/66.45 | 1827.58/160.01 | 170.27/250.12 | 1078.25/765.39 | 1864.76/1640.73 | 2943.01/2295.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 1 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 24 | 24 |

## Total TD by New-Job Count

| New jobs | Greedy | Reference PPO | Stability PPO |
|---:|---:|---:|---:|
| 1 | 516.96 +/- 343.96 |
| 3 | 1396.37 +/- 626.68 |
| 5 | 1045.78 +/- 912.16 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 12 | 728.12 | 1654.08 | 170.27 | 202.07 | 227.69 | 126.25 | 21.00 |
| normal | Stability PPO | 12 | 800.59 | 1655.50 | 170.27 | 547.42 | 609.86 | 271.75 | 10.67 |
| normal | Greedy | 12 | 121.41 | 1838.00 | 170.27 | 832.48 | 2038.45 | 0.00 | 0.00 |
| urgent | Reference PPO | 12 | 770.41 | 1666.08 | 170.27 | 231.33 | 1021.70 | 126.42 | 22.92 |
| urgent | Stability PPO | 12 | 758.82 | 1647.25 | 170.27 | 559.76 | 1362.89 | 267.92 | 10.08 |
| urgent | Greedy | 12 | 129.16 | 1817.17 | 170.27 | 1324.02 | 3847.56 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed05_init50_new1_urgent_kp0p8730088486172605` (`1450.00`).
- Among fixed-Backbone methods, `greedy` has the lowest mean total TD (`2943.01`), while `greedy` has the lowest mean MK (`1827.58`).
- `greedy` is the fastest fixed-Backbone method at `125.29` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `126.33` and old machine changes `21.96`.
- `full_ppo_stability` has mean MK `1651.38`, total TD `986.37`, old flips `269.83`, and old machine changes `10.38`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `8` / `0.25` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_ppo_compare/20260907_153214`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
