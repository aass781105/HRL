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
| full_ppo_reference | 1.000 | 806.11/292.86 | 1642.17/84.22 | 391.12/631.86 | 436.18/617.20 | 827.30/939.35 | 125.08/80.51 | 22.77/9.18 |
| full_ppo_stability | 1.000 | 846.75/341.02 | 1639.22/74.54 | 737.44/787.13 | 444.42/618.03 | 1181.85/1095.57 | 253.28/173.96 | 11.58/4.77 |
| greedy | 1.000 | 138.94/74.09 | 1812.70/136.46 | 1145.23/904.44 | 1887.01/1776.02 | 3032.24/2520.65 | 0.00/0.00 | 0.00/0.00 |
| greedy_alns | 1.000 | 265.24/167.74 | 1812.33/140.62 | 1031.46/825.89 | 1862.82/1752.03 | 2894.29/2387.84 | 0.00/0.00 | 0.00/0.00 |
| greedy_beam3 | 1.000 | 729.14/539.39 | 1795.17/130.70 | 842.87/662.32 | 1683.21/1573.78 | 2526.07/2066.12 | 0.00/0.00 | 0.00/0.00 |
| greedy_beam3_alns | 1.000 | 1067.15/777.18 | 1796.53/134.15 | 812.56/608.64 | 1679.35/1621.24 | 2491.91/2023.19 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 12 | 25 |
| greedy_alns | 2 | 3 |
| greedy_beam3 | 40 | 32 |
| greedy_beam3_alns | 6 | 0 |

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
| normal | Reference PPO | 30 | 820.48 | 1641.13 | 371.29 | 122.90 | 22.37 |
| normal | Stability PPO | 30 | 847.65 | 1638.13 | 745.33 | 251.80 | 11.43 |
| normal | Greedy | 30 | 136.93 | 1811.77 | 2197.27 | 0.00 | 0.00 |
| normal | Greedy + Restricted ALNS | 30 | 256.49 | 1808.03 | 2117.60 | 0.00 | 0.00 |
| normal | Greedy + Beam-3 | 30 | 714.34 | 1796.10 | 1777.90 | 0.00 | 0.00 |
| normal | Greedy + Beam-3 + Restricted ALNS | 30 | 1031.16 | 1796.10 | 1777.90 | 0.00 | 0.00 |
| urgent | Reference PPO | 30 | 791.73 | 1643.20 | 1283.31 | 127.27 | 23.17 |
| urgent | Stability PPO | 30 | 845.84 | 1640.30 | 1618.38 | 254.77 | 11.73 |
| urgent | Greedy | 30 | 140.96 | 1813.63 | 3867.21 | 0.00 | 0.00 |
| urgent | Greedy + Restricted ALNS | 30 | 273.99 | 1816.63 | 3670.97 | 0.00 | 0.00 |
| urgent | Greedy + Beam-3 | 30 | 743.95 | 1794.23 | 3274.24 | 0.00 | 0.00 |
| urgent | Greedy + Beam-3 + Restricted ALNS | 30 | 1103.13 | 1796.97 | 3205.91 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed05_init50_new1_urgent_kp0p8730088486172605` (`1450.00`).
- Among fixed-Backbone methods, `greedy_beam3_alns` has the lowest mean total TD (`2491.91`), while `greedy_beam3` has the lowest mean MK (`1795.17`).
- `greedy` is the fastest fixed-Backbone method at `138.94` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `125.08` and old machine changes `22.77`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.
- Greedy + ALNS changes mean total TD by `4.5%` versus Greedy and changes mean runtime from `138.94` to `265.24` ms.
- `full_ppo_stability` has mean MK `1639.22`, total TD `1181.85`, old flips `253.28`, and old machine changes `11.58`; compare it with `full_ppo_reference` on the same cases.
- Greedy + Beam-3 changes mean total TD by `16.7%` versus Greedy and changes mean runtime from `138.94` to `729.14` ms.
- Greedy + Beam-3 + ALNS changes mean total TD by `17.8%` versus Greedy and changes mean runtime from `138.94` to `1067.15` ms.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `3`. ALNS iterations/time limit: `4` / `0.15` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_greedy_compare/20260906_165816`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
