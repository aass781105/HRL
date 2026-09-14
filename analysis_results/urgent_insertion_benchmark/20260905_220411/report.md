# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[30]`; inserted jobs: `[30]`; k values: `[-1.0]`.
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
| full_ppo | 1.000 | 1155.46/0.00 | 1734.00/0.00 | 10590.31/0.00 | 27415.10/0.00 | 38005.41/0.00 | 119.00/0.00 | 10.00/0.00 |
| greedy | 1.000 | 1807.41/0.00 | 2636.00/0.00 | 11174.31/0.00 | 54285.10/0.00 | 65459.41/0.00 | 0.00/0.00 | 0.00/0.00 |
| paper_pareto_astar | 1.000 | 2259.91/0.00 | 2478.00/0.00 | 17854.31/0.00 | 57777.10/0.00 | 75631.41/0.00 | 0.00/0.00 | 0.00/0.00 |
| regret2 | 1.000 | 7803.94/0.00 | 2725.00/0.00 | 7895.31/0.00 | 50355.10/0.00 | 58250.41/0.00 | 0.00/0.00 | 0.00/0.00 |
| regret2_alns | 1.000 | 7972.98/0.00 | 2725.00/0.00 | 7895.31/0.00 | 50355.10/0.00 | 58250.41/0.00 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5 | 1.000 | 33374.22/0.00 | 2472.00/0.00 | 1395.15/0.00 | 44476.10/0.00 | 45871.25/0.00 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5_alns | 1.000 | 35008.17/0.00 | 2472.00/0.00 | 1395.15/0.00 | 44476.10/0.00 | 45871.25/0.00 | 0.00/0.00 | 0.00/0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo` on `seed01_init30_new30_km1p0` (`38005.41`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo` on `seed01_init30_new30_km1p0` (`1734.00`).
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights\lower_level\referencePPO.pth`.
- Position cap: `2` (`0` means every future queue slot). Beam width: `3`. ALNS iterations/time limit: `1` / `0.05` seconds.
- Paper expansion/candidate limits: `30` / `3`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark/20260905_220411`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
