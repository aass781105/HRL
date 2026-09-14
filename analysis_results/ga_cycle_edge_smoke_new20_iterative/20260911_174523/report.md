# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[40]`; inserted jobs: `[20]`; due sampling: `alpha Uniform(-0.1, 1.5)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha`; new-job due dates are `due = alpha * initial_MK`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `ga_insertion` (Genetic algorithm insertion): Fixed-backbone GA with fixed new-operation machine/gap/priority genes. Uniformly random topological interleaving of the old DAG and new job chains constructs feasible initial individuals without greedy seeding or objective optimization. Offspring undergo gap-sort repair and cycle checks, then deterministic cycle-edge repair across machine edges, bounded mutation retries, and designated-parent fallback. Duplicates are counted, not endlessly resampled; generations are fixed without early stopping.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ga_insertion | 1.000 | 735.33/0.00 | 2807.00/0.00 | 1675.59/0.00 | 54946.70/0.00 | 717.52/0.00 | 55664.21/0.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 1 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| ga_insertion | 1 | 1 |

## Total TD by New-Job Count

| New jobs | Genetic algorithm insertion |
|---:|---:|
| 20 | 55664.21 +/- 0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Genetic algorithm insertion | 1 | 735.33 | 2807.00 | 1675.59 | 54946.70 | 55664.21 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `ga_insertion` on `seed01_init40_new20_mk_work_a1p4100_kp0` (`55664.21`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `ga_insertion` on `seed01_init40_new20_mk_work_a1p4100_kp0` (`2807.00`).
- Among fixed-Backbone methods, `ga_insertion` has the lowest mean total TD (`55664.21`), while `ga_insertion` has the lowest mean MK (`2807.00`).
- `ga_insertion` is the fastest fixed-Backbone method at `735.33` ms mean. Reference PPO was not included in this run.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/ga_cycle_edge_smoke_new20_iterative/20260911_174523`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
