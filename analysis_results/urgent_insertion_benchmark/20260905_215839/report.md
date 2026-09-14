# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `12`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[30, 40, 50]`; inserted jobs: `[1, 5]`; k values: `[5.0, -1.0]`.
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

| Method | Feasible | Runtime ms mean/std | MK mean/std | Old TD mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo | 1.000 | 555.97/124.48 | 1312.08/285.20 | 107.51/119.95 | 765.66/1027.68 | 873.17/1140.62 | 47.67/22.09 | 17.25/4.42 |
| greedy | 1.000 | 548.15/455.94 | 1389.00/308.71 | 287.87/375.78 | 824.83/1103.24 | 1112.70/1472.81 | 0.00/0.00 | 0.00/0.00 |
| paper_pareto_astar | 1.000 | 974.05/653.99 | 1316.25/297.65 | 391.24/324.92 | 1095.66/1548.67 | 1486.91/1665.02 | 0.00/0.00 | 0.00/0.00 |
| regret2 | 1.000 | 987.07/859.86 | 1382.08/317.66 | 275.34/355.55 | 826.91/1109.20 | 1102.25/1458.04 | 0.00/0.00 | 0.00/0.00 |
| regret2_alns | 1.000 | 1165.38/1072.75 | 1382.08/317.66 | 275.34/355.55 | 826.91/1109.20 | 1102.25/1458.04 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5 | 1.000 | 7936.93/8493.63 | 1339.92/301.34 | 221.38/247.37 | 812.08/1112.03 | 1033.46/1351.50 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5_alns | 1.000 | 8894.77/9660.32 | 1338.17/301.40 | 219.32/243.92 | 814.33/1116.42 | 1033.65/1351.85 | 0.00/0.00 | 0.00/0.00 |

## Interpretation

- Best single feasible case by total TD: `greedy` on `seed01_init50_new1_kp5p0` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo` on `seed01_init30_new1_kp5p0` (`877.00`).
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights\lower_level\referencePPO.pth`.
- Position cap: `8` (`0` means every future queue slot). Beam width: `5`. ALNS iterations/time limit: `3` / `0.1` seconds.
- Paper expansion/candidate limits: `60` / `8`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark/20260905_215839`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
