# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `120`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `greedy` (Greedy): due/work-priority sequential insertion.
- `regret2` (Regret-2): Regret-2 first-operation lookahead followed by sequential insertion.
- `regret2_alns` (Regret-2 + Restricted ALNS): Regret-2 plus restricted destroy/repair over new jobs only.
- `regret2_beam5` (Regret-2 + Beam-5): Regret-2 job selection with Beam-5 insertion states.
- `regret2_beam5_alns` (Regret-2 + Beam-5 + Restricted ALNS): Beam-5 followed by restricted destroy/repair over new jobs only.
- `paper_pareto_astar` (Paper Pareto-A*): Adaptation of the local PDF algorithm using Pareto filtering of `G`, `H`, and `F`.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Old TD mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 818.23/283.04 | 1657.43/102.60 | 458.29/595.11 | 440.36/587.81 | 898.65/916.31 | 127.31/86.44 | 22.88/9.00 |
| full_ppo_stability | 1.000 | 855.95/338.86 | 1652.28/100.49 | 821.23/901.51 | 438.69/589.05 | 1259.92/1174.76 | 263.39/188.30 | 11.46/4.92 |
| greedy | 1.000 | 137.41/93.30 | 1819.55/146.44 | 1273.16/1049.07 | 1965.28/1759.62 | 3238.45/2624.45 | 0.00/0.00 | 0.00/0.00 |
| paper_pareto_astar | 1.000 | 191.27/107.53 | 1791.41/150.33 | 1980.56/2251.88 | 2225.48/1924.22 | 4206.05/3543.60 | 0.00/0.00 | 0.00/0.00 |
| regret2 | 1.000 | 211.06/150.02 | 1814.96/140.97 | 1324.11/1085.75 | 1964.93/1744.72 | 3289.04/2608.36 | 0.00/0.00 | 0.00/0.00 |
| regret2_alns | 1.000 | 419.05/282.00 | 1810.04/138.60 | 1193.48/1025.37 | 1942.60/1744.30 | 3136.07/2505.63 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5 | 1.000 | 1857.54/1443.93 | 1783.78/133.47 | 843.59/672.25 | 1679.47/1490.61 | 2523.06/1932.73 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5_alns | 1.000 | 2668.15/2019.45 | 1784.17/132.52 | 837.93/655.99 | 1651.24/1474.92 | 2489.17/1900.73 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 6 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 21 | 15 |
| regret2 | 0 | 9 |
| regret2_alns | 2 | 6 |
| regret2_beam5 | 72 | 39 |
| regret2_beam5_alns | 14 | 5 |
| paper_pareto_astar | 11 | 46 |

## Total TD by New-Job Count

| New jobs | Greedy | Regret-2 | Regret-2 + Restricted ALNS | Regret-2 + Beam-5 | Regret-2 + Beam-5 + Restricted ALNS | Paper Pareto-A* | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 672.65 +/- 513.18 |
| 3 | 1372.71 +/- 1206.10 |
| 5 | 1734.41 +/- 1356.25 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 60 | 828.53 | 1654.95 | 467.63 | 123.68 | 22.10 |
| normal | Stability PPO | 60 | 857.74 | 1649.47 | 827.86 | 259.78 | 11.27 |
| normal | Greedy | 60 | 136.49 | 1817.40 | 2460.77 | 0.00 | 0.00 |
| normal | Paper Pareto-A* | 60 | 193.31 | 1794.60 | 3567.09 | 0.00 | 0.00 |
| normal | Regret-2 | 60 | 211.01 | 1810.58 | 2644.28 | 0.00 | 0.00 |
| normal | Regret-2 + Restricted ALNS | 60 | 413.03 | 1806.15 | 2464.68 | 0.00 | 0.00 |
| normal | Regret-2 + Beam-5 | 60 | 1799.95 | 1774.40 | 1934.75 | 0.00 | 0.00 |
| normal | Regret-2 + Beam-5 + Restricted ALNS | 60 | 2591.54 | 1774.52 | 1906.03 | 0.00 | 0.00 |
| urgent | Reference PPO | 60 | 807.92 | 1659.92 | 1329.67 | 130.93 | 23.65 |
| urgent | Stability PPO | 60 | 854.16 | 1655.10 | 1691.99 | 267.00 | 11.65 |
| urgent | Greedy | 60 | 138.33 | 1821.70 | 4016.13 | 0.00 | 0.00 |
| urgent | Paper Pareto-A* | 60 | 189.23 | 1788.22 | 4845.01 | 0.00 | 0.00 |
| urgent | Regret-2 | 60 | 211.11 | 1819.33 | 3933.81 | 0.00 | 0.00 |
| urgent | Regret-2 + Restricted ALNS | 60 | 425.07 | 1813.93 | 3807.47 | 0.00 | 0.00 |
| urgent | Regret-2 + Beam-5 | 60 | 1915.14 | 1793.15 | 3111.36 | 0.00 | 0.00 |
| urgent | Regret-2 + Beam-5 + Restricted ALNS | 60 | 2744.75 | 1793.83 | 3072.31 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed13_init50_new1_normal_kp2p09514487764092` (`1351.00`).
- Among fixed-Backbone methods, `regret2_beam5_alns` has the lowest mean total TD (`2489.17`), while `regret2_beam5` has the lowest mean MK (`1783.78`).
- `greedy` is the fastest fixed-Backbone method at `137.41` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `127.31` and old machine changes `22.88`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.
- `full_ppo_stability` has mean MK `1652.28`, total TD `1259.92`, old flips `263.39`, and old machine changes `11.46`; compare it with `full_ppo_reference` on the same cases.
- Beam-5 reduces mean total TD by `23.3%` versus Regret-2, but its mean runtime is `1857.54` ms versus `211.06` ms.
- Restricted ALNS after Beam-5 changes mean total TD by `1.34%` and changes mean runtime by `+43.6%`.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `8` / `0.25` seconds.
- Paper expansion/candidate limits: `150` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_greedy_compare_20seed_cap2/20260906_233729`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
