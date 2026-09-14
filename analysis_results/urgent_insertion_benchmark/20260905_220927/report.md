# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `270`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[30, 40, 50]`; inserted jobs: `[1, 5, 10, 20, 30]`; k values: `[5.0, 1.0, 0.0, -0.5, -1.0, -1.5]`.
- Cut rule: `t_cut = 0.5 * initial_makespan`; all new jobs arrive at `t_cut`.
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
- `full_ppo`: the reference lower PPO reschedules the post-cut subproblem. It is a comparison baseline, not the fixed-backbone insertion method.

## Paper Adaptation

The source is `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.

## Aggregate Results

| Method             | Feasible | Runtime ms mean/std |    MK mean/std | Old TD mean/std |   New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
| ------------------ | -------: | ------------------: | -------------: | --------------: | ----------------: | ----------------: | -----------------: | ----------------: |
| full_ppo           |    1.000 |       806.74/286.29 | 1659.65/395.59 | 2848.31/3833.23 |   7514.89/9324.05 | 10363.20/13022.78 |        82.67/59.68 |        19.13/4.78 |
| greedy             |    1.000 |       518.56/474.26 | 2113.21/703.31 | 4368.45/4640.88 | 17381.49/20427.95 | 21749.93/24829.92 |          0.00/0.00 |         0.00/0.00 |
| paper_pareto_astar |    1.000 |       713.20/660.51 | 2009.41/640.97 | 9458.24/9289.74 | 18344.60/20675.87 | 27802.84/29077.25 |          0.00/0.00 |         0.00/0.00 |
| regret2            |    1.000 |     2002.07/2362.52 | 2094.96/689.20 | 4097.44/4081.51 | 17095.85/19909.39 | 21193.29/23732.74 |          0.00/0.00 |         0.00/0.00 |
| regret2_alns       |    1.000 |     2178.75/2400.80 | 2091.11/694.47 | 3888.33/4057.20 | 16926.97/19744.90 | 20815.29/23568.14 |          0.00/0.00 |         0.00/0.00 |
| regret2_beam5      |    1.000 |   10121.72/10053.87 | 2060.86/683.12 |  1129.42/888.15 | 15282.68/17603.46 | 16412.10/18175.00 |          0.00/0.00 |         0.00/0.00 |
| regret2_beam5_alns |    1.000 |   10842.00/10389.99 | 2060.17/684.65 |  1120.06/870.14 | 15218.81/17547.03 | 16338.87/18107.31 |          0.00/0.00 |         0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the six methods that preserve the old Backbone; `full_ppo` is excluded because it is allowed to change old machines/order.

| Method             | Total TD wins | MK wins |
| ------------------ | ------------: | ------: |
| greedy             |            50 |      39 |
| paper_pareto_astar |            12 |     139 |
| regret2            |             0 |      20 |
| regret2_alns       |             4 |       5 |
| regret2_beam5      |           160 |      57 |
| regret2_beam5_alns |            44 |      10 |

## Total TD by New-Job Count

| New jobs |                Greedy |                Beam-5 |           Beam-5+ALNS |                 Paper |              Full PPO |
| -------: | --------------------: | --------------------: | --------------------: | --------------------: | --------------------: |
|        1 |    1130.48 +/- 551.32 |     976.64 +/- 491.50 |     976.64 +/- 491.50 |    1250.28 +/- 635.66 |     559.14 +/- 330.77 |
|        5 |   4872.28 +/- 2589.36 |   3588.51 +/- 1856.06 |   3552.75 +/- 1837.57 |   5066.52 +/- 2481.40 |   1912.81 +/- 1227.70 |
|       10 |  11737.35 +/- 5898.99 |   8913.67 +/- 4276.32 |   8898.59 +/- 4282.14 |  15129.62 +/- 4817.88 |   5053.93 +/- 3191.62 |
|       20 | 31952.73 +/- 14149.92 | 24933.60 +/- 10590.53 | 24789.67 +/- 10511.38 | 43782.83 +/- 12344.85 |  15588.17 +/- 8395.46 |
|       30 | 59056.82 +/- 23117.68 | 43648.10 +/- 15626.29 | 43476.70 +/- 15627.25 | 73784.94 +/- 17116.09 | 28701.95 +/- 14364.87 |

## Interpretation

- Best single feasible case by total TD: `greedy` on `seed01_init50_new1_kp5p0` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo` on `seed01_init30_new1_kp5p0` (`877.00`).
- Among fixed-Backbone methods, `regret2_beam5_alns` has the lowest mean total TD (`16338.87`), while `paper_pareto_astar` has the lowest mean MK (`2009.41`).
- Beam-5 reduces mean total TD by `22.6%` versus Regret-2, but its mean runtime is `10121.72` ms versus `2002.07` ms.
- Restricted ALNS after Beam-5 changes mean total TD by `0.45%` and changes mean runtime by `+7.1%`; it is an incremental refinement, not a replacement for Beam-5.
- The adapted paper method has mean MK `2009.41` but mean total TD `27802.84`. This is expected because the paper's `G/H/F` search is Cmax-oriented and does not optimize TD.
- `greedy` is the fastest fixed-Backbone method at `518.56` ms mean. `full_ppo` is not a fixed-Backbone alternative: it has mean old flips `82.67` and old machine changes `19.13`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights\lower_level\referencePPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `5`. ALNS iterations/time limit: `4` / `0.15` seconds.
- Paper expansion/candidate limits: `100` / `5`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark/20260905_220927`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
