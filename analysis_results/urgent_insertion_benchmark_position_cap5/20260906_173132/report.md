# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `60`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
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
| full_ppo_reference | 1.000 | 802.89/279.50 | 1642.17/84.22 | 391.12/631.86 | 436.18/617.20 | 827.30/939.35 | 125.08/80.51 | 22.77/9.18 |
| full_ppo_stability | 1.000 | 835.12/328.08 | 1639.22/74.54 | 737.44/787.13 | 444.42/618.03 | 1181.85/1095.57 | 253.28/173.96 | 11.58/4.77 |
| greedy | 1.000 | 313.38/179.16 | 1736.55/117.37 | 764.90/721.50 | 1100.74/1094.88 | 1865.64/1658.59 | 0.00/0.00 | 0.00/0.00 |
| greedy_alns | 1.000 | 498.91/306.59 | 1731.12/114.01 | 729.99/696.20 | 1072.57/1095.97 | 1802.56/1630.86 | 0.00/0.00 | 0.00/0.00 |
| greedy_beam3 | 1.000 | 1813.93/1350.01 | 1723.93/114.85 | 718.83/645.27 | 938.44/1039.24 | 1657.27/1532.10 | 0.00/0.00 | 0.00/0.00 |
| greedy_beam3_alns | 1.000 | 2416.12/1860.36 | 1719.55/113.37 | 681.97/633.98 | 940.67/1048.11 | 1622.64/1526.94 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 16 | 26 |
| greedy_alns | 6 | 5 |
| greedy_beam3 | 26 | 18 |
| greedy_beam3_alns | 12 | 11 |

## Total TD by New-Job Count

| New jobs | Greedy | Greedy + Restricted ALNS | Greedy + Beam-3 | Greedy + Beam-3 + Restricted ALNS | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 535.27 +/- 381.81 |
| 3 | 1386.46 +/- 826.47 |
| 5 | 1623.83 +/- 1454.90 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 30 | 813.65 | 1641.13 | 371.29 | 122.90 | 22.37 |
| normal | Stability PPO | 30 | 833.23 | 1638.13 | 745.33 | 251.80 | 11.43 |
| normal | Greedy | 30 | 308.59 | 1753.57 | 1321.29 | 0.00 | 0.00 |
| normal | Greedy + Restricted ALNS | 30 | 459.49 | 1744.13 | 1232.73 | 0.00 | 0.00 |
| normal | Greedy + Beam-3 | 30 | 1703.53 | 1734.30 | 1077.06 | 0.00 | 0.00 |
| normal | Greedy + Beam-3 + Restricted ALNS | 30 | 2257.58 | 1728.73 | 1032.41 | 0.00 | 0.00 |
| urgent | Reference PPO | 30 | 792.13 | 1643.20 | 1283.31 | 127.27 | 23.17 |
| urgent | Stability PPO | 30 | 837.00 | 1640.30 | 1618.38 | 254.77 | 11.73 |
| urgent | Greedy | 30 | 318.16 | 1719.53 | 2409.99 | 0.00 | 0.00 |
| urgent | Greedy + Restricted ALNS | 30 | 538.32 | 1718.10 | 2372.40 | 0.00 | 0.00 |
| urgent | Greedy + Beam-3 | 30 | 1924.34 | 1713.57 | 2237.47 | 0.00 | 0.00 |
| urgent | Greedy + Beam-3 + Restricted ALNS | 30 | 2574.66 | 1710.37 | 2212.87 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed05_init50_new1_urgent_kp0p8730088486172605` (`1450.00`).
- Among fixed-Backbone methods, `greedy_beam3_alns` has the lowest mean total TD (`1622.64`), while `greedy_beam3_alns` has the lowest mean MK (`1719.55`).
- `greedy` is the fastest fixed-Backbone method at `313.38` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `125.08` and old machine changes `22.77`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.
- Greedy + ALNS changes mean total TD by `3.4%` versus Greedy and changes mean runtime from `313.38` to `498.91` ms.
- `full_ppo_stability` has mean MK `1639.22`, total TD `1181.85`, old flips `253.28`, and old machine changes `11.58`; compare it with `full_ppo_reference` on the same cases.
- Greedy + Beam-3 changes mean total TD by `11.2%` versus Greedy and changes mean runtime from `313.38` to `1813.93` ms.
- Greedy + Beam-3 + ALNS changes mean total TD by `13.0%` versus Greedy and changes mean runtime from `313.38` to `2416.12` ms.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `5` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `3`. ALNS iterations/time limit: `4` / `0.15` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_position_cap5/20260906_173132`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
