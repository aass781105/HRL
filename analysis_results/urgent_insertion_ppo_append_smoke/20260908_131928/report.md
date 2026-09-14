# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`; new-job due dates are `due = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `insertion` (Insertion): Official fixed-backbone insertion method: multi-start incremental search followed by restricted local relocation.
- `ppo_append` (PPO append after fixed old schedule): Reference PPO schedules only new jobs after the fixed tail of every old machine queue.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1350.71/0.00 | 1624.00/0.00 | 1910.76/0.00 | 2228.83/0.00 | 539.30/0.00 | 2768.13/0.00 | 227.00/0.00 | 36.00/0.00 |
| insertion | 1.000 | 561.41/0.00 | 1650.00/0.00 | 1910.76/0.00 | 2741.16/0.00 | 659.30/0.00 | 3400.47/0.00 | 0.00/0.00 | 0.00/0.00 |
| ppo_append | 1.000 | 32.51/0.00 | 1716.00/0.00 | 1910.76/0.00 | 1910.76/0.00 | 1952.30/0.00 | 3863.07/0.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| insertion | 1 | 1 |
| ppo_append | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Insertion | PPO append after fixed old schedule | Reference PPO |
|---:|---:|---:|---:|
| 1 | 3400.47 +/- 0.00 | 3863.07 +/- 0.00 | 2768.13 +/- 0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| urgent | Reference PPO | 1 | 1350.71 | 1624.00 | 1910.76 | 2228.83 | 2768.13 | 227.00 | 36.00 |
| urgent | Insertion | 1 | 561.41 | 1650.00 | 1910.76 | 2741.16 | 3400.47 | 0.00 | 0.00 |
| urgent | PPO append after fixed old schedule | 1 | 32.51 | 1716.00 | 1910.76 | 1910.76 | 3863.07 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed01_init50_new1_urgent_km0p8363249198706899` (`2768.13`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new1_urgent_km0p8363249198706899` (`1624.00`).
- Among fixed-Backbone methods, `insertion` has the lowest mean total TD (`3400.47`), while `insertion` has the lowest mean MK (`1650.00`).
- `ppo_append` is the fastest fixed-Backbone method at `32.51` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `227.00` and old machine changes `36.00`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_ppo_append_smoke/20260908_131928`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
