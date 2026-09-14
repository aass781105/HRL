# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `1`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[5]`; inserted jobs: `[5]`; due sampling: `alpha Uniform(0.5, 1.0) and K Uniform(7.0, 10.0)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha` and `K`; new-job due dates are `due = t_cut + alpha * (initial_MK - t_cut) + K * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `insertion` (Insertion): Official fixed-backbone insertion method: multi-start incremental search followed by restricted local relocation.
- `ppo_append` (PPO append after fixed old schedule): Reference PPO schedules only new jobs after the fixed tail of every old machine queue.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 225.01/0.00 | 422.00/0.00 | 532.32/0.00 | 686.27/0.00 | 0.00/0.00 | 686.27/0.00 | 2.00/0.00 | 6.00/0.00 |
| insertion | 1.000 | 368.26/0.00 | 473.00/0.00 | 532.32/0.00 | 532.32/0.00 | 0.00/0.00 | 532.32/0.00 | 0.00/0.00 | 0.00/0.00 |
| ppo_append | 1.000 | 112.26/0.00 | 495.00/0.00 | 532.32/0.00 | 532.32/0.00 | 0.00/0.00 | 532.32/0.00 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| insertion | 1 | 1 |
| ppo_append | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Insertion | PPO append after fixed old schedule | Reference PPO |
|---:|---:|---:|---:|
| 5 | 532.32 +/- 0.00 | 532.32 +/- 0.00 | 686.27 +/- 0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 1 | 225.01 | 422.00 | 532.32 | 686.27 | 686.27 | 2.00 | 6.00 |
| normal | Insertion | 1 | 368.26 | 473.00 | 532.32 | 532.32 | 532.32 | 0.00 | 0.00 |
| normal | PPO append after fixed old schedule | 1 | 112.26 | 495.00 | 532.32 | 532.32 | 532.32 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `insertion` on `seed01_init5_new5_normal_a0p5382_kp7p306200427961693` (`532.32`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init5_new5_normal_a0p5382_kp7p306200427961693` (`422.00`).
- Among fixed-Backbone methods, `insertion` has the lowest mean total TD (`532.32`), while `insertion` has the lowest mean MK (`473.00`).
- `ppo_append` is the fastest fixed-Backbone method at `112.26` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `2.00` and old machine changes `6.00`.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_due_mk_work_smoke/20260908_150222`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
