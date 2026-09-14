# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `2`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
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
| full_ppo_reference | 1.000 | 302.77/30.61 | 1590.00/8.00 | 0.00/0.00 | 337.57/255.29 | 337.57/255.29 | 32.50/0.50 | 19.00/1.00 |
| full_ppo_stability | 1.000 | 332.49/29.63 | 1593.00/11.00 | 13.52/5.07 | 304.57/267.29 | 318.08/262.22 | 59.50/6.50 | 9.00/3.00 |
| greedy | 1.000 | 98.20/52.30 | 1665.00/13.00 | 27.59/23.00 | 577.57/306.29 | 605.16/329.29 | 0.00/0.00 | 0.00/0.00 |
| paper_pareto_astar | 1.000 | 90.12/0.34 | 1652.00/0.00 | 50.59/0.00 | 564.57/319.29 | 615.16/319.29 | 0.00/0.00 | 0.00/0.00 |
| regret2 | 1.000 | 51.38/1.78 | 1665.00/13.00 | 27.59/23.00 | 577.57/306.29 | 605.16/329.29 | 0.00/0.00 | 0.00/0.00 |
| regret2_alns | 1.000 | 50.47/1.59 | 1665.00/13.00 | 27.59/23.00 | 577.57/306.29 | 605.16/329.29 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5 | 1.000 | 88.76/2.01 | 1652.00/0.00 | 50.59/0.00 | 564.57/319.29 | 615.16/319.29 | 0.00/0.00 | 0.00/0.00 |
| regret2_beam5_alns | 1.000 | 88.68/1.75 | 1652.00/0.00 | 50.59/0.00 | 564.57/319.29 | 615.16/319.29 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the six methods that preserve the old Backbone; `full_ppo` is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy | 2 | 1 |
| paper_pareto_astar | 0 | 0 |
| regret2 | 0 | 0 |
| regret2_alns | 0 | 0 |
| regret2_beam5 | 0 | 1 |
| regret2_beam5_alns | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Greedy | Beam-5 | Beam-5+ALNS | Paper | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 605.16 +/- 329.29 | 615.16 +/- 319.29 | 615.16 +/- 319.29 | 615.16 +/- 319.29 | 337.57 +/- 255.29 | 318.08 +/- 262.22 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_stability` on `seed01_init50_new1_normal_kp1p4237685005437286` (`55.86`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new1_normal_kp1p4237685005437286` (`1582.00`).
- Among fixed-Backbone methods, `greedy` has the lowest mean total TD (`605.16`), while `paper_pareto_astar` has the lowest mean MK (`1652.00`).
- Beam-5 reduces mean total TD by `-1.7%` versus Regret-2, but its mean runtime is `88.76` ms versus `51.38` ms.
- Restricted ALNS after Beam-5 changes mean total TD by `0.00%` and changes mean runtime by `+-0.1%`; it is an incremental refinement, not a replacement for Beam-5.
- The adapted paper method has mean MK `1652.00` but mean total TD `615.16`. This is expected because the paper's `G/H/F` search is Cmax-oriented and does not optimize TD.
- `regret2_alns` is the fastest fixed-Backbone method at `50.47` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `32.50` and old machine changes `19.00`.
- `full_ppo_stability` has mean MK `1593.00`, total TD `318.08`, old flips `59.50`, and old machine changes `9.00`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Position cap: `2` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.
- Beam width: `2`. ALNS iterations/time limit: `1` / `0.05` seconds.
- Paper expansion/candidate limits: `20` / `3`.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_benchmark_smoke/20260906_112224`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
