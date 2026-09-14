# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `60`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `greedy`: due/work-priority sequential insertion.
- `regret2`: Regret-2 first-operation lookahead followed by sequential insertion.
- `regret2_alns`: Regret-2 plus restricted destroy/repair over new jobs only.
- `regret2_beam5`: Regret-2 job selection with Beam-5 insertion states.
- `regret2_beam5_alns`: Beam-5 followed by restricted destroy/repair over new jobs only.
- `paper_pareto_astar`: adaptation of the local PDF algorithm, using Pareto filtering of `G=Cmax'-Cmax` and `H=Cmax-b`, with `I=max(tz-H,0)` and `F=G+I`.
- `full_ppo_reference`: the reference lower PPO reschedules the post-cut subproblem. It is a comparison baseline, not the fixed-backbone insertion method.
- `full_ppo_stability`: stabilityPPO reschedules the same post-cut subproblem with its stability pair state enabled. It is also a comparison baseline, not a fixed-backbone insertion method.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Old TD mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 782.56/284.04 | 1642.17/84.22 | 391.12/631.86 | 436.18/617.20 | 827.30/939.35 | 125.08/80.51 | 22.77/9.18 |
| full_ppo_stability | 1.000 | 779.35/303.88 | 1639.22/74.54 | 737.44/787.13 | 444.42/618.03 | 1181.85/1095.57 | 253.28/173.96 | 11.58/4.77 |
| greedy | 1.000 | 133.18/79.54 | 1812.70/136.46 | 1145.23/904.44 | 1887.01/1776.02 | 3032.24/2520.65 | 0.00/0.00 | 0.00/0.00 |
| paper_pareto_astar | 1.000 | 175.30/96.22 | 1788.97/132.21 | 2012.73/2480.74 | 2087.45/1823.01 | 4100.18/3464.87 | 0.00/0.00 | 0.00/0.00 |
| regret2 | 1.000 | 212.75/152.90 | 1815.63/141.72 | 1251.13/1097.27 | 1885.37/1599.03 | 3136.50/2497.73 | 0.00/0.00 | 0.00/0.00 |
| regret2_alns | 1.000 | 340.49/225.71 | 1804.58/135.03 | 1121.84/1056.24 | 1862.59/1591.76 | 2984.43/2420.71 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5 | 1.000 | 1731.46/1357.68 | 1775.50/119.09 | 772.35/617.37 | 1632.42/1521.58 | 2404.77/1968.74 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5_alns | 1.000 | 2384.95/1837.73 | 1777.43/121.28 | 777.48/587.95 | 1610.74/1525.51 | 2388.21/1942.61 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the six methods that preserve the old Backbone; `full_ppo` is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 11 | 9 |
| paper_pareto_astar | 4 | 19 |
| regret2 | 0 | 4 |
| regret2_alns | 2 | 4 |
| regret2_beam5 | 38 | 23 |
| regret2_beam5_alns | 5 | 1 |

## Total TD by New-Job Count

| New jobs | Greedy | Beam-5 | Beam-5+ALNS | Paper | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 961.53 +/- 646.04 | 841.21 +/- 595.96 | 841.21 +/- 595.96 | 1387.78 +/- 980.54 | 410.83 +/- 388.59 | 535.27 +/- 381.81 |
| 3 | 3331.89 +/- 1660.81 | 2689.13 +/- 1359.09 | 2673.47 +/- 1367.31 | 4543.63 +/- 2148.73 | 863.74 +/- 797.39 | 1386.46 +/- 826.47 |
| 5 | 4803.31 +/- 2893.29 | 3683.97 +/- 2294.27 | 3649.96 +/- 2242.75 | 6369.13 +/- 4211.37 | 1207.34 +/- 1241.40 | 1623.83 +/- 1454.90 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new1_normal_kp1p5348399400973127` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed05_init50_new1_urgent_kp0p8730088486172605` (`1450.00`).
- Among fixed-Backbone methods, `regret2_beam5_alns` has the lowest mean total TD (`2388.21`), while `regret2_beam5` has the lowest mean MK (`1775.50`).
- Beam-5 reduces mean total TD by `23.3%` versus Regret-2, but its mean runtime is `1731.46` ms versus `212.75` ms.
- Restricted ALNS after Beam-5 changes mean total TD by `0.69%` and changes mean runtime by `+37.7%`; it is an incremental refinement, not a replacement for Beam-5.
- The adapted paper method has mean MK `1788.97` but mean total TD `4100.18`. This is expected because the paper's `G/H/F` search is Cmax-oriented and does not optimize TD.
- `greedy` is the fastest fixed-Backbone method at `133.18` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `125.08` and old machine changes `22.77`.
- `full_ppo_stability` has mean MK `1639.22`, total TD `1181.85`, old flips `253.28`, and old machine changes `11.58`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `4` / `0.15` seconds.
- Paper expansion/candidate limits: `100` / `5`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark/20260906_112452`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
