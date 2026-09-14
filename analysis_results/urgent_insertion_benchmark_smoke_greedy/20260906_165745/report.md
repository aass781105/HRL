# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `2`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `greedy` (Greedy): due/work-priority sequential insertion.
- `greedy_alns` (Greedy + Restricted ALNS): Greedy initial solution followed by restricted destroy/repair over new jobs only.
- `greedy_beam3` (Greedy + Beam-3): Greedy job order with Beam-3 insertion states.
- `greedy_beam3_alns` (Greedy + Beam-3 + Restricted ALNS): Greedy + Beam-3 followed by restricted destroy/repair over new jobs only.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Old TD mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 318.49/23.90 | 1590.00/8.00 | 0.00/0.00 | 337.57/255.29 | 337.57/255.29 | 32.50/0.50 | 19.00/1.00 |
| full_ppo_stability | 1.000 | 341.14/7.35 | 1593.00/11.00 | 13.52/5.07 | 304.57/267.29 | 318.08/262.22 | 59.50/6.50 | 9.00/3.00 |
| greedy | 1.000 | 44.18/1.82 | 1665.00/13.00 | 27.59/23.00 | 577.57/306.29 | 605.16/329.29 | 0.00/0.00 | 0.00/0.00 |
| greedy_alns | 1.000 | 44.18/2.14 | 1665.00/13.00 | 27.59/23.00 | 577.57/306.29 | 605.16/329.29 | 0.00/0.00 | 0.00/0.00 |
| greedy_beam3 | 1.000 | 118.33/3.60 | 1652.00/0.00 | 50.59/0.00 | 564.57/319.29 | 615.16/319.29 | 0.00/0.00 | 0.00/0.00 |
| greedy_beam3_alns | 1.000 | 117.20/1.84 | 1652.00/0.00 | 50.59/0.00 | 564.57/319.29 | 615.16/319.29 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 2 | 1 |
| greedy_alns | 0 | 0 |
| greedy_beam3 | 0 | 1 |
| greedy_beam3_alns | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Greedy | Greedy + Restricted ALNS | Greedy + Beam-3 | Greedy + Beam-3 + Restricted ALNS | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 318.08 +/- 262.22 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 1 | 342.39 | 1582.00 | 82.27 | 33.00 | 18.00 |
| normal | Stability PPO | 1 | 348.49 | 1582.00 | 55.86 | 66.00 | 6.00 |
| normal | Greedy | 1 | 42.36 | 1678.00 | 275.86 | 0.00 | 0.00 |
| normal | Greedy + Restricted ALNS | 1 | 42.03 | 1678.00 | 275.86 | 0.00 | 0.00 |
| normal | Greedy + Beam-3 | 1 | 114.73 | 1652.00 | 295.86 | 0.00 | 0.00 |
| normal | Greedy + Beam-3 + Restricted ALNS | 1 | 115.36 | 1652.00 | 295.86 | 0.00 | 0.00 |
| urgent | Reference PPO | 1 | 294.59 | 1598.00 | 592.86 | 32.00 | 20.00 |
| urgent | Stability PPO | 1 | 333.79 | 1604.00 | 580.31 | 53.00 | 12.00 |
| urgent | Greedy | 1 | 46.00 | 1652.00 | 934.45 | 0.00 | 0.00 |
| urgent | Greedy + Restricted ALNS | 1 | 46.32 | 1652.00 | 934.45 | 0.00 | 0.00 |
| urgent | Greedy + Beam-3 | 1 | 121.93 | 1652.00 | 934.45 | 0.00 | 0.00 |
| urgent | Greedy + Beam-3 + Restricted ALNS | 1 | 119.04 | 1652.00 | 934.45 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_stability` on `seed01_init50_new1_normal_kp1p4237685005437286` (`55.86`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new1_normal_kp1p4237685005437286` (`1582.00`).
- Among fixed-Backbone methods, `greedy` has the lowest mean total TD (`605.16`), while `greedy_beam3` has the lowest mean MK (`1652.00`).
- `greedy_alns` is the fastest fixed-Backbone method at `44.18` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `32.50` and old machine changes `19.00`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.
- Greedy + ALNS changes mean total TD by `0.0%` versus Greedy and changes mean runtime from `44.18` to `44.18` ms.
- `full_ppo_stability` has mean MK `1593.00`, total TD `318.08`, old flips `59.50`, and old machine changes `9.00`; compare it with `full_ppo_reference` on the same cases.
- Greedy + Beam-3 changes mean total TD by `-1.7%` versus Greedy and changes mean runtime from `44.18` to `118.33` ms.
- Greedy + Beam-3 + ALNS changes mean total TD by `-1.7%` versus Greedy and changes mean runtime from `44.18` to `117.20` ms.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `3`. ALNS iterations/time limit: `2` / `0.1` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_smoke_greedy/20260906_165745`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
