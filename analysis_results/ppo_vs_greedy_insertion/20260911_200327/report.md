# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `30`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[40]`; inserted jobs: `[5, 10, 20]`; due sampling: `alpha Uniform(-0.1, 1.5)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha`; new-job due dates are `due = alpha * initial_MK`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `greedy_insertion` (Greedy insertion): Official fixed-backbone greedy insertion method: multi-start incremental search followed by restricted local relocation.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1296.58/254.47 | 1641.70/193.57 | 3280.61/2093.56 | 6563.94/4779.99 | 3114.05/3830.19 | 9677.99/8327.65 | 279.27/137.77 | 40.80/5.49 |
| greedy_insertion | 1.000 | 6409.39/4538.97 | 1727.70/222.85 | 3280.61/2093.56 | 6400.16/4610.35 | 5444.02/5916.89 | 11844.18/10003.20 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 1 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy_insertion | 30 | 30 |

## Total TD by New-Job Count

| New jobs | Greedy insertion | Reference PPO |
|---:|---:|---:|
| 5 | 6181.58 +/- 3674.81 | 5223.99 +/- 3259.25 |
| 10 | 9315.59 +/- 4702.45 | 7421.10 +/- 3835.79 |
| 20 | 20035.37 +/- 12610.32 | 16388.89 +/- 10618.16 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Reference PPO | 30 | 1296.58 | 1641.70 | 3280.61 | 6563.94 | 9677.99 | 279.27 | 40.80 |
| mk_work | Greedy insertion | 30 | 6409.39 | 1727.70 | 3280.61 | 6400.16 | 11844.18 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1491.29`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `greedy_insertion` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1335.00`).
- Among fixed-Backbone methods, `greedy_insertion` has the lowest mean total TD (`11844.18`), while `greedy_insertion` has the lowest mean MK (`1727.70`).
- `greedy_insertion` is the fastest fixed-Backbone method at `6409.39` ms mean. `full_ppo_reference` has mean old flips `279.27` and old machine changes `40.80`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/ppo_vs_greedy_insertion/20260911_200327`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
