# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `120`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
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

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frontier2 | 1.000 | 1289.01/1461.48 | 1709.36/118.46 | 338.08/437.96 | 755.84/778.44 | 559.29/679.49 | 1315.13/1232.20 | 0.00/0.00 | 0.00/0.00 |
| full_ppo_reference | 1.000 | 684.84/253.01 | 1657.43/102.60 | 338.08/437.96 | 458.29/595.11 | 440.36/587.81 | 898.65/916.31 | 127.31/86.44 | 22.88/9.00 |
| full_ppo_stability | 1.000 | 750.61/308.02 | 1652.28/100.49 | 338.08/437.96 | 821.23/901.51 | 438.69/589.05 | 1259.92/1174.76 | 263.39/188.30 | 11.46/4.92 |
| inc_all | 1.000 | 137.77/121.95 | 1711.32/114.40 | 338.08/437.96 | 742.60/759.94 | 621.59/636.19 | 1364.19/1224.64 | 0.00/0.00 | 0.00/0.00 |
| inc_dual_local | 1.000 | 475.09/357.35 | 1694.68/112.03 | 338.08/437.96 | 701.29/692.07 | 519.67/622.11 | 1220.96/1132.58 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_local | 1.000 | 749.92/650.61 | 1692.56/109.58 | 338.08/437.96 | 705.16/719.76 | 491.23/615.74 | 1196.38/1116.01 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 4 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_all | 33 | 43 |
| inc_dual_local | 54 | 43 |
| inc_multistart_local | 23 | 21 |
| frontier2 | 10 | 13 |

## Total TD by New-Job Count

| New jobs | Optimized incremental Greedy | Optimized dual-search + local | Optimized multistart + local | Optimized Frontier-2 | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 672.65 +/- 513.18 |
| 3 | 1372.71 +/- 1206.10 |
| 5 | 1734.41 +/- 1356.25 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Optimized Frontier-2 | 60 | 1226.06 | 1710.95 | 338.08 | 669.25 | 872.90 | 0.00 | 0.00 |
| normal | Reference PPO | 60 | 687.17 | 1654.95 | 338.08 | 417.80 | 467.63 | 123.68 | 22.10 |
| normal | Stability PPO | 60 | 750.19 | 1649.47 | 338.08 | 777.48 | 827.86 | 259.78 | 11.27 |
| normal | Optimized incremental Greedy | 60 | 126.64 | 1716.55 | 338.08 | 635.24 | 929.88 | 0.00 | 0.00 |
| normal | Optimized dual-search + local | 60 | 463.28 | 1693.55 | 338.08 | 621.71 | 785.45 | 0.00 | 0.00 |
| normal | Optimized multistart + local | 60 | 719.37 | 1689.32 | 338.08 | 629.69 | 765.13 | 0.00 | 0.00 |
| urgent | Optimized Frontier-2 | 60 | 1351.95 | 1707.77 | 338.08 | 842.42 | 1757.35 | 0.00 | 0.00 |
| urgent | Reference PPO | 60 | 682.51 | 1659.92 | 338.08 | 498.79 | 1329.67 | 130.93 | 23.65 |
| urgent | Stability PPO | 60 | 751.04 | 1655.10 | 338.08 | 864.99 | 1691.99 | 267.00 | 11.65 |
| urgent | Optimized incremental Greedy | 60 | 148.91 | 1706.08 | 338.08 | 849.95 | 1798.49 | 0.00 | 0.00 |
| urgent | Optimized dual-search + local | 60 | 486.89 | 1695.82 | 338.08 | 780.88 | 1656.47 | 0.00 | 0.00 |
| urgent | Optimized multistart + local | 60 | 780.48 | 1695.80 | 338.08 | 780.62 | 1627.63 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `inc_dual_local` on `seed01_init50_new1_normal_kp1p4237685005437286` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed13_init50_new1_normal_kp2p09514487764092` (`1351.00`).
- Among fixed-Backbone methods, `inc_multistart_local` has the lowest mean total TD (`1196.38`), while `inc_multistart_local` has the lowest mean MK (`1692.56`).
- `inc_all` is the fastest fixed-Backbone method at `137.77` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `127.31` and old machine changes `22.88`.
- `full_ppo_stability` has mean MK `1652.28`, total TD `1259.92`, old flips `263.39`, and old machine changes `11.46`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `8` / `0.25` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `analysis_results/urgent_insertion_benchmark_optimized_ppo_20seed/20260907_001956`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
