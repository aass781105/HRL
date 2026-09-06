# Urgent Insertion Benchmark

## Optimization Experiments (2026-09-06)

`optimize_insertion.py` is the separate optimization runner. It preserves
the historical benchmark implementation/results and never retrains PPO.
All methods retain the same old-assignment/order/time constraints and
the original `0.5 MK + 0.5 TD` objective.

```cmd
"C:\Users\123\anaconda3\envs\newest_environment\python.exe" analysis\urgent_insertion_benchmark\optimize_insertion.py --methods inc_all screen_local portfolio_local inc_multistart_local
```

Defaults are seeds 1-10, 50 initial jobs, 1/3/5 new jobs, both due groups.
Use `--seeds 11 12 13 14 15` for the separate holdout sweep.
Each result is saved immediately, with full schedule details for newer runs.
Runtime excludes file output and the independent full-DAG audit.

`incremental_evaluation.py` only supports construction of the next operation
in an incomplete new job. It is not used to evaluate removal/relocation,
where advancing operations would invalidate monotone delay propagation.

Run `test_optimization.py` for small cycle, locked-operation, signature and
evaluator regression tests. `consolidate_optimization.py` consolidates complete
sweeps into `analysis_results/insertion_optimization/comparison_all.csv` and
`optimization_report.md`; incomplete/smoke runs are excluded.

Historical `_state_signature` ignores old positions and can merge distinct
gaps. Experimental Beam methods use the complete machine queue as a signature.
Historical results are not silently relabeled as corrected Beam results.

This benchmark is independent of `hrl_main.py` and the dynamic event
environment. It evaluates urgent-job insertion on a fixed old schedule
backbone.

## Model and Case Construction

- `referencePPO.pth` creates the common old schedule backbone.
- The old machine assignment and old relative machine order are fixed for the
  insertion methods.
- Operations that have started before `t_cut` are locked.
- The simplified benchmark uses 50 initial jobs, 1/3/5 inserted jobs, ten
  seeds per condition, and urgent/normal due groups for 60 cases total.
- `t_cut` is sampled uniformly from 10% to 80% of the initial makespan; all
  new jobs arrive at `t_cut`.
- Urgent `k` is sampled from `Uniform(-1, 1)` and normal `k` from
  `Uniform(1, 3)`.
- New due dates are generated as
  `due_abs = t_cut + k * total_work`, and the local subproblem uses
  `due_rel = due_abs - t_cut`.
- The same old schedule, processing times, due dates, new-job batch, and cut
  point are used by every method in a case.

## Compared Methods

1. `greedy`
2. `greedy_alns`, Greedy followed by restricted destroy/repair.
3. `greedy_beam3`, Greedy job order with Beam-3 insertion states.
4. `greedy_beam3_alns`, Greedy + Beam-3 followed by restricted destroy/repair.
5. `regret2`
6. `regret2_alns`
7. `regret2_beam5`
8. `regret2_beam5_alns`
9. `paper_pareto_astar`, an adaptation of
   `A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf`
10. `full_ppo_reference`, which fully reschedules the post-cut subproblem with
   `referencePPO.pth`.
11. `full_ppo_stability`, which fully reschedules the same post-cut subproblem
   with `stabilityPPO.pth` and its stability pair state enabled.

The paper method uses the paper's insertion quantities:

- `G = Cmax_after - Cmax_before`
- `H = Cmax_before - end_of_inserted_operation`
- `I = max(tz - H, 0)`
- `F = G + I`

The paper's original objective is makespan. TD is reported as an additional
evaluation metric, not silently added to the paper score.

## Example

From the repository root:

```powershell
rtk proxy C:\Users\123\anaconda3\envs\newest_environment\python.exe analysis\urgent_insertion_benchmark\run_urgent_insertion_benchmark.py --random-cases --seeds 1 2 3 4 5 6 7 8 9 10 --init-jobs 50 --new-jobs 1 3 5 --due-groups urgent normal --position-cap 2
```

Use `--position-cap 0` to evaluate every future queue position. The default
cap samples deterministic anchor positions to keep the full experiment
tractable. All failures are recorded in `summary.csv` and `report.md`; no
method is silently replaced by another method.

## Outputs

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases.
- `due_method_summary.csv`: method means separated into urgent and normal cases.
- `schedule_details.csv`: operation-level schedules.
- `case_metadata.csv`: fixed case-generation metadata.
- `gantt/`: one before/after multi-panel Gantt chart per case.
- `report.md`: generated interpretation and paper adaptation notes.

## PPO Comparison

Use the existing insertion benchmark and PPO benchmark CSV files to generate a
paired comparison without rerunning scheduling:

```powershell
rtk proxy C:\Users\123\anaconda3\envs\newest_environment\python.exe analysis\urgent_insertion_benchmark\compare_with_ppo.py
```

The comparison is separated by inserted job count (`1`, `3`, `5`) and due
group (`Normal`, `Urgent`). It writes `paired_case_results.csv`,
`comparison_summary.csv`, `comparison_new1.csv`, `comparison_new3.csv`,
`comparison_new5.csv`, and `ppo_comparison_report.md` under the paired
comparison output directory.

The PPO methods are full post-cut rescheduling baselines, while insertion
methods preserve the old schedule backbone. Their TD and runtime values are
therefore useful for engineering comparison, but are not a strict
equal-feasible-domain comparison.
